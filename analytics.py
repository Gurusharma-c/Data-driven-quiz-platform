# analytics.py - Topic performance, attendance, host analytics, quiz reports

import json
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

TOPIC_SUGGESTIONS = [
    'Python Basics',
    'OOP',
    'Data Structures',
    'DBMS',
    'Operating Systems',
    'General',
]


DEFAULT_MAX_ATTEMPTS = 1


def get_submitted_attempt_count(cur, quiz_id: int, user_id: int) -> int:
    cur.execute(
        '''
        SELECT COUNT(*) AS count FROM quiz_attempts
        WHERE quiz_id = ? AND user_id = ? AND submitted_at IS NOT NULL
        ''',
        (quiz_id, user_id),
    )
    return cur.fetchone()['count']


def get_extra_attempts_granted(cur, quiz_id: int, user_id: int) -> int:
    cur.execute(
        'SELECT extra_attempts FROM quiz_attempt_allowances WHERE quiz_id = ? AND user_id = ?',
        (quiz_id, user_id),
    )
    row = cur.fetchone()
    return row['extra_attempts'] if row else 0


def get_max_attempts(cur, quiz_id: int, user_id: int) -> int:
    return DEFAULT_MAX_ATTEMPTS + get_extra_attempts_granted(cur, quiz_id, user_id)


def get_attempt_status(cur, quiz_id: int, user_id: int) -> Dict[str, Any]:
    """Return attempt usage and whether the student may attempt again."""
    used = get_submitted_attempt_count(cur, quiz_id, user_id)
    max_attempts = get_max_attempts(cur, quiz_id, user_id)
    cur.execute(
        '''
        SELECT id FROM quiz_attempts
        WHERE quiz_id = ? AND user_id = ? AND submitted_at IS NOT NULL
        ORDER BY submitted_at DESC LIMIT 1
        ''',
        (quiz_id, user_id),
    )
    latest = cur.fetchone()
    return {
        'attempts_used': used,
        'max_attempts': max_attempts,
        'can_attempt': used < max_attempts,
        'latest_attempt_id': latest['id'] if latest else None,
    }


def grant_extra_attempt(cur, quiz_id: int, user_id: int, granted_by: int) -> int:
    """Host grants one additional attempt. Returns new max_attempts for that user."""
    cur.execute(
        '''
        INSERT INTO quiz_attempt_allowances (quiz_id, user_id, extra_attempts, granted_by, updated_at)
        VALUES (?, ?, 1, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(quiz_id, user_id) DO UPDATE SET
            extra_attempts = extra_attempts + 1,
            granted_by = excluded.granted_by,
            updated_at = CURRENT_TIMESTAMP
        ''',
        (quiz_id, user_id, granted_by),
    )
    return get_max_attempts(cur, quiz_id, user_id)


def classify_performance(accuracy_pct: float) -> str:
    """Classify accuracy: Strong >= 80%, Average 50-79%, Weak < 50%."""
    if accuracy_pct >= 80:
        return 'Strong'
    if accuracy_pct >= 50:
        return 'Average'
    return 'Weak'


def classification_css(classification: str) -> str:
    return {
        'Strong': 'badge-success',
        'Average': 'badge-warning',
        'Weak': 'badge-danger',
    }.get(classification, 'badge-neutral')


def _empty_topic_row(topic: str) -> Dict[str, Any]:
    return {
        'topic': topic,
        'attempted': 0,
        'total': 0,
        'correct': 0,
        'accuracy_pct': 0.0,
        'classification': classify_performance(0),
    }


def _finalize_topic_rows(rows: Dict[str, Dict[str, int]]) -> List[Dict[str, Any]]:
    result = []
    for topic in sorted(rows.keys()):
        attempted = rows[topic]['attempted']
        total = rows[topic]['total']
        correct = rows[topic]['correct']
        accuracy = round((correct / total) * 100, 1) if total else 0.0
        result.append({
            'topic': topic,
            'attempted': attempted,
            'total': total,
            'correct': correct,
            'accuracy_pct': accuracy,
            'classification': classify_performance(accuracy),
        })
    return result


def compute_topic_stats_for_attempt(cur, attempt_id: int) -> List[Dict[str, Any]]:
    """Topic-wise stats for a single quiz attempt."""
    cur.execute(
        '''
        SELECT a.answers_json, a.quiz_id
        FROM quiz_attempts a
        WHERE a.id = ?
        ''',
        (attempt_id,),
    )
    attempt = cur.fetchone()
    if not attempt:
        return []

    answers_map = json.loads(attempt['answers_json'] or '{}')
    cur.execute(
        '''
        SELECT q.id, q.topic,
               MAX(CASE WHEN o.is_correct = 1 THEN o.id END) AS correct_option_id
        FROM questions q
        LEFT JOIN options o ON o.question_id = q.id
        WHERE q.quiz_id = ?
        GROUP BY q.id, q.topic
        ''',
        (attempt['quiz_id'],),
    )
    stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {'attempted': 0, 'total': 0, 'correct': 0}
    )
    for row in cur.fetchall():
        topic = row['topic'] or 'General'
        stats[topic]['total'] += 1
        selected = answers_map.get(str(row['id']))
        if selected is None:
            selected = answers_map.get(row['id'])
        if selected is None:
            continue
        stats[topic]['attempted'] += 1
        try:
            selected_option_id = int(selected)
        except (TypeError, ValueError):
            continue
        if (
            row['correct_option_id'] is not None
            and selected_option_id == int(row['correct_option_id'])
        ):
            stats[topic]['correct'] += 1

    return _finalize_topic_rows(stats)


def aggregate_topic_stats(stats_lists: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Merge topic stats from multiple attempts (student dashboard / history)."""
    combined: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {'attempted': 0, 'total': 0, 'correct': 0}
    )
    for stats in stats_lists:
        for row in stats:
            combined[row['topic']]['attempted'] += row['attempted']
            combined[row['topic']]['total'] += row['total']
            combined[row['topic']]['correct'] += row['correct']
    return _finalize_topic_rows(combined)


def compute_user_topic_stats(cur, user_id: int) -> List[Dict[str, Any]]:
    """Aggregate topic performance across all submitted attempts for a user."""
    cur.execute(
        'SELECT id FROM quiz_attempts WHERE user_id = ? AND submitted_at IS NOT NULL',
        (user_id,),
    )
    attempt_ids = [r['id'] for r in cur.fetchall()]
    if not attempt_ids:
        return []
    return aggregate_topic_stats(
        [compute_topic_stats_for_attempt(cur, aid) for aid in attempt_ids]
    )


def get_classroom_member_ids(cur, classroom_id: int, exclude_host_id: Optional[int] = None) -> List[int]:
    """Return student user IDs enrolled in a classroom (excluding host)."""
    cur.execute(
        '''
        SELECT user_id FROM classroom_members
        WHERE classroom_id = ?
        ''',
        (classroom_id,),
    )
    member_ids = [r['user_id'] for r in cur.fetchall()]
    if exclude_host_id is not None:
        member_ids = [uid for uid in member_ids if uid != exclude_host_id]
    return member_ids


def record_quiz_start(cur, quiz_id: int, user_id: int) -> None:
    """Mark student present when they open the quiz."""
    cur.execute(
        '''
        INSERT INTO quiz_attendance (quiz_id, user_id, status, started_at)
        VALUES (?, ?, 'present', CURRENT_TIMESTAMP)
        ON CONFLICT(quiz_id, user_id) DO UPDATE SET
            status = 'present',
            started_at = COALESCE(quiz_attendance.started_at, CURRENT_TIMESTAMP)
        ''',
        (quiz_id, user_id),
    )


def record_quiz_submit(cur, quiz_id: int, user_id: int, attempt_id: int) -> None:
    """Update attendance on submission."""
    cur.execute(
        '''
        INSERT INTO quiz_attendance (quiz_id, user_id, status, started_at, submitted_at, attempt_id)
        VALUES (?, ?, 'present', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, ?)
        ON CONFLICT(quiz_id, user_id) DO UPDATE SET
            status = 'present',
            submitted_at = CURRENT_TIMESTAMP,
            attempt_id = excluded.attempt_id,
            started_at = COALESCE(quiz_attendance.started_at, CURRENT_TIMESTAMP)
        ''',
        (quiz_id, user_id, attempt_id),
    )


def get_quiz_attendance_detail(cur, quiz_id: int, classroom_id: int, host_id: int) -> Dict[str, Any]:
    """Full attendance roster for a quiz."""
    member_ids = get_classroom_member_ids(cur, classroom_id, exclude_host_id=host_id)
    total_students = len(member_ids)

    if not member_ids:
        return {
            'total_students': 0,
            'present_count': 0,
            'absent_count': 0,
            'attendance_percentage': 0.0,
            'students': [],
        }

    placeholders = ','.join('?' * len(member_ids))
    cur.execute(
        f'''
        SELECT
            u.id AS user_id,
            u.username,
            qa.started_at,
            qa.submitted_at,
            qa.attempt_id,
            qa.status AS attendance_status,
            a.score,
            a.total_questions
        FROM users u
        LEFT JOIN quiz_attendance qa ON qa.user_id = u.id AND qa.quiz_id = ?
        LEFT JOIN quiz_attempts a ON a.id = qa.attempt_id
        WHERE u.id IN ({placeholders})
        ORDER BY u.username COLLATE NOCASE
        ''',
        [quiz_id] + member_ids,
    )

    students = []
    present_count = 0
    for row in cur.fetchall():
        row = dict(row)
        is_present = row['started_at'] is not None or row['submitted_at'] is not None
        if is_present:
            present_count += 1
        students.append({
            'user_id': row['user_id'],
            'username': row['username'],
            'status': 'Present' if is_present else 'Absent',
            'started_at': row['started_at'],
            'submitted_at': row['submitted_at'],
            'score': row['score'],
            'total_questions': row['total_questions'],
            **get_attempt_status(cur, quiz_id, row['user_id']),
        })

    absent_count = total_students - present_count
    attendance_pct = round((present_count / total_students) * 100, 1) if total_students else 0.0

    return {
        'total_students': total_students,
        'present_count': present_count,
        'absent_count': absent_count,
        'attendance_percentage': attendance_pct,
        'students': students,
    }


def get_quiz_attendance_summary(cur, quiz_id: int, classroom_id: int, host_id: int) -> Dict[str, Any]:
    """Lightweight attendance counts for API / list views."""
    detail = get_quiz_attendance_detail(cur, quiz_id, classroom_id, host_id)
    return {
        'total_students': detail['total_students'],
        'present_count': detail['present_count'],
        'absent_count': detail['absent_count'],
        'attendance_percentage': detail['attendance_percentage'],
        'attendance': detail['present_count'],
    }


def _quiz_attempt_scores(cur, quiz_id: int) -> List[Dict[str, Any]]:
    """Best submitted score per user (handles retakes)."""
    cur.execute(
        '''
        SELECT a.user_id, u.username, a.score,
               a.total_questions, a.submitted_at
        FROM quiz_attempts a
        JOIN users u ON u.id = a.user_id
        WHERE a.quiz_id = ? AND a.submitted_at IS NOT NULL
          AND a.id = (
              SELECT best.id
              FROM quiz_attempts best
              WHERE best.quiz_id = a.quiz_id
                AND best.user_id = a.user_id
                AND best.submitted_at IS NOT NULL
              ORDER BY best.score DESC, best.submitted_at ASC, best.id ASC
              LIMIT 1
          )
        ORDER BY a.score DESC, a.submitted_at ASC, a.id ASC
        ''',
        (quiz_id,),
    )
    return [dict(r) for r in cur.fetchall()]


def compute_quiz_topic_breakdown(cur, quiz_id: int) -> List[Dict[str, Any]]:
    """Class-wide topic performance for a quiz (all submitted attempts)."""
    cur.execute('SELECT id FROM quiz_attempts WHERE quiz_id = ? AND submitted_at IS NOT NULL', (quiz_id,))
    attempt_ids = [r['id'] for r in cur.fetchall()]
    if not attempt_ids:
        return []
    return aggregate_topic_stats(
        [compute_topic_stats_for_attempt(cur, aid) for aid in attempt_ids]
    )


def generate_or_update_quiz_report(cur, quiz_id: int, classroom_id: int, host_id: int) -> Dict[str, Any]:
    """Build and persist a quiz summary report."""
    cur.execute('SELECT title FROM quizzes WHERE id = ?', (quiz_id,))
    quiz_row = cur.fetchone()
    if not quiz_row:
        raise ValueError('Quiz not found')

    cur.execute('SELECT name FROM classrooms WHERE id = ?', (classroom_id,))
    classroom_row = cur.fetchone()

    attendance = get_quiz_attendance_detail(cur, quiz_id, classroom_id, host_id)
    scores = _quiz_attempt_scores(cur, quiz_id)

    score_values = [s['score'] for s in scores]
    total_questions = scores[0]['total_questions'] if scores else 0
    average_score = round(sum(score_values) / len(score_values), 2) if score_values else 0.0
    highest_score = max(score_values) if score_values else 0
    lowest_score = min(score_values) if score_values else 0

    top_performers = [
        {
            'username': s['username'],
            'score': s['score'],
            'total_questions': s['total_questions'],
            'submitted_at': s['submitted_at'],
        }
        for s in scores[:5]
    ]

    topic_breakdown = compute_quiz_topic_breakdown(cur, quiz_id)

    report_payload = {
        'quiz_name': quiz_row['title'],
        'classroom_name': classroom_row['name'] if classroom_row else '',
        'total_students': attendance['total_students'],
        'total_participants': len(scores),
        'present_count': attendance['present_count'],
        'absent_count': attendance['absent_count'],
        'attendance_percentage': attendance['attendance_percentage'],
        'average_score': average_score,
        'highest_score': highest_score,
        'lowest_score': lowest_score,
        'total_questions': total_questions,
        'top_performers': top_performers,
        'topic_breakdown': topic_breakdown,
    }

    cur.execute(
        '''
        INSERT INTO quiz_summary_reports (
            quiz_id, classroom_id, total_students, total_participants,
            present_count, absent_count, attendance_percentage,
            average_score, highest_score, lowest_score,
            top_performers_json, topic_breakdown_json, report_data_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(quiz_id) DO UPDATE SET
            total_students = excluded.total_students,
            total_participants = excluded.total_participants,
            present_count = excluded.present_count,
            absent_count = excluded.absent_count,
            attendance_percentage = excluded.attendance_percentage,
            average_score = excluded.average_score,
            highest_score = excluded.highest_score,
            lowest_score = excluded.lowest_score,
            top_performers_json = excluded.top_performers_json,
            topic_breakdown_json = excluded.topic_breakdown_json,
            report_data_json = excluded.report_data_json,
            generated_at = CURRENT_TIMESTAMP
        ''',
        (
            quiz_id,
            classroom_id,
            attendance['total_students'],
            len(scores),
            attendance['present_count'],
            attendance['absent_count'],
            attendance['attendance_percentage'],
            average_score,
            highest_score,
            lowest_score,
            json.dumps(top_performers),
            json.dumps(topic_breakdown),
            json.dumps(report_payload),
        ),
    )

    cur.execute('SELECT id, generated_at FROM quiz_summary_reports WHERE quiz_id = ?', (quiz_id,))
    saved = cur.fetchone()
    report_payload['report_id'] = saved['id']
    report_payload['generated_at'] = saved['generated_at']
    return report_payload


def get_quiz_report(cur, quiz_id: int) -> Optional[Dict[str, Any]]:
    cur.execute('SELECT * FROM quiz_summary_reports WHERE quiz_id = ?', (quiz_id,))
    row = cur.fetchone()
    if not row:
        return None
    row = dict(row)
    if row.get('report_data_json'):
        report = json.loads(row['report_data_json'])
        if any('total' not in topic for topic in report.get('topic_breakdown', [])):
            report['topic_breakdown'] = compute_quiz_topic_breakdown(cur, quiz_id)
        return report
    topic_breakdown = json.loads(row['topic_breakdown_json'] or '[]')
    if any('total' not in topic for topic in topic_breakdown):
        topic_breakdown = compute_quiz_topic_breakdown(cur, quiz_id)
    return {
        'report_id': row['id'],
        'generated_at': row['generated_at'],
        'total_students': row['total_students'],
        'total_participants': row['total_participants'],
        'present_count': row['present_count'],
        'absent_count': row['absent_count'],
        'attendance_percentage': row['attendance_percentage'],
        'average_score': row['average_score'],
        'highest_score': row['highest_score'],
        'lowest_score': row['lowest_score'],
        'top_performers': json.loads(row['top_performers_json'] or '[]'),
        'topic_breakdown': topic_breakdown,
    }


def get_host_classroom_analytics(cur, classroom_id: int, host_id: int) -> Dict[str, Any]:
    """Classroom-wide analytics for host dashboard."""
    cur.execute(
        '''
        SELECT id, title, is_published, published_at, created_at
        FROM quizzes WHERE classroom_id = ?
        ORDER BY created_at DESC
        ''',
        (classroom_id,),
    )
    quizzes = [dict(q) for q in cur.fetchall()]
    published_quizzes = [q for q in quizzes if q['is_published']]

    member_ids = get_classroom_member_ids(cur, classroom_id, exclude_host_id=host_id)
    total_students = len(member_ids)

    quiz_analytics = []
    all_scores = []
    total_present = 0
    total_possible_attendance = 0

    for quiz in published_quizzes:
        attendance = get_quiz_attendance_summary(cur, quiz['id'], classroom_id, host_id)
        cur.execute(
            '''
            SELECT AVG(score) AS avg_score, MAX(score) AS max_score, MIN(score) AS min_score,
                   COUNT(*) AS attempt_count
            FROM quiz_attempts
            WHERE quiz_id = ? AND submitted_at IS NOT NULL
            ''',
            (quiz['id'],),
        )
        score_row = dict(cur.fetchone())
        avg_score = round(score_row['avg_score'], 2) if score_row['avg_score'] is not None else 0.0

        cur.execute('SELECT id FROM quiz_summary_reports WHERE quiz_id = ?', (quiz['id'],))
        has_report = cur.fetchone() is not None

        quiz_analytics.append({
            'quiz_id': quiz['id'],
            'title': quiz['title'],
            'published_at': quiz['published_at'],
            'attempt_count': score_row['attempt_count'] or 0,
            'average_score': avg_score,
            'highest_score': score_row['max_score'] or 0,
            'lowest_score': score_row['min_score'] or 0,
            'attendance_percentage': attendance['attendance_percentage'],
            'present_count': attendance['present_count'],
            'absent_count': attendance['absent_count'],
            'total_students': attendance['total_students'],
            'has_report': has_report,
        })

        cur.execute(
            'SELECT score FROM quiz_attempts WHERE quiz_id = ? AND submitted_at IS NOT NULL',
            (quiz['id'],),
        )
        all_scores.extend(r['score'] for r in cur.fetchall())
        total_present += attendance['present_count']
        total_possible_attendance += attendance['total_students']

    classroom_avg = round(sum(all_scores) / len(all_scores), 2) if all_scores else 0.0
    attendance_rate = (
        round((total_present / total_possible_attendance) * 100, 1)
        if total_possible_attendance else 0.0
    )

    return {
        'total_quizzes': len(published_quizzes),
        'total_students': total_students,
        'average_score': classroom_avg,
        'attendance_rate': attendance_rate,
        'highest_score': max(all_scores) if all_scores else 0,
        'lowest_score': min(all_scores) if all_scores else 0,
        'total_attempts': len(all_scores),
        'quiz_analytics': quiz_analytics,
    }


def get_attendance_history(cur, classroom_id: int, host_id: int) -> List[Dict[str, Any]]:
    """Attendance summary for every published quiz in a classroom."""
    cur.execute(
        '''
        SELECT id, title, published_at
        FROM quizzes
        WHERE classroom_id = ? AND is_published = 1
        ORDER BY published_at DESC
        ''',
        (classroom_id,),
    )
    history = []
    for quiz in cur.fetchall():
        summary = get_quiz_attendance_summary(cur, quiz['id'], classroom_id, host_id)
        history.append({
            'quiz_id': quiz['id'],
            'quiz_title': quiz['title'],
            'published_at': quiz['published_at'],
            **summary,
        })
    return history


def all_students_submitted(cur, quiz_id: int, classroom_id: int, host_id: int) -> bool:
    """True when every enrolled student has at least one submitted attempt."""
    member_ids = get_classroom_member_ids(cur, classroom_id, exclude_host_id=host_id)
    if not member_ids:
        return False
    for user_id in member_ids:
        if get_submitted_attempt_count(cur, quiz_id, user_id) == 0:
            return False
    return True


def is_quiz_session_expired(cur, quiz_id: int) -> bool:
    """True when overall quiz timer has elapsed since publish."""
    cur.execute(
        'SELECT timing_mode, overall_time_seconds, published_at FROM quizzes WHERE id = ?',
        (quiz_id,),
    )
    row = cur.fetchone()
    if not row or not row['published_at']:
        return False
    if row['timing_mode'] != 'overall' or not row['overall_time_seconds']:
        return False
    cur.execute(
        "SELECT datetime(?, '+' || ? || ' seconds') <= datetime('now') AS expired",
        (row['published_at'], row['overall_time_seconds']),
    )
    return bool(cur.fetchone()['expired'])


def should_send_quiz_email(cur, quiz_id: int, classroom_id: int, host_id: int) -> tuple:
    """
    Return (should_send: bool, trigger_reason: str|None).
    Sends when all students submitted OR overall timer expired.
    """
    if all_students_submitted(cur, quiz_id, classroom_id, host_id):
        return True, 'all_submitted'
    if is_quiz_session_expired(cur, quiz_id):
        return True, 'timer_expired'
    return False, None
