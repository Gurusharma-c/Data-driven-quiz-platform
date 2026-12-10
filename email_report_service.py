# email_report_service.py
# Two email flows:
#   1. on_quiz_published  -> notify all class members (students) that quiz is live
#                        -> schedule host report email for 120 min after publish
#   2. on_quiz_submitted  -> if ALL members submitted, send host report immediately
#   3. Host report email  -> quiz summary with scores, top/bottom, topic breakdown

import logging
import smtplib
import ssl
from datetime import datetime
from html import escape
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from threading import Lock, Timer, Thread
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask

from config import (
    APP_NAME,
    MAIL_DEFAULT_SENDER,
    MAIL_ENABLED,
    MAIL_PASSWORD,
    MAIL_PORT,
    MAIL_SERVER,
    MAIL_USE_SSL,
    MAIL_USE_TLS,
    MAIL_USERNAME,
)
from db import get_db
from analytics import (
    _quiz_attempt_scores,
    generate_or_update_quiz_report,
    get_quiz_report,
    should_send_quiz_email,
)

logger = logging.getLogger(__name__)

_send_lock = Lock()
_host_report_timers: Dict[int, Timer] = {}   # quiz_id -> Timer for 120-min host report

HOST_REPORT_DELAY_SECONDS = 120 * 60  # 120 minutes


# ──────────────────────────────────────────────────────────────
# Core SMTP helper
# ──────────────────────────────────────────────────────────────

def _send_smtp_email(to_email: str, subject: str, html_body: str) -> None:
    """Send a single HTML email. Raises on any failure."""
    if not MAIL_ENABLED:
        raise RuntimeError(
            'Email is disabled. Set MAIL_ENABLED=True in your .env file.'
        )
    if not MAIL_USERNAME or not MAIL_PASSWORD:
        raise RuntimeError('MAIL_USERNAME and MAIL_PASSWORD must be set in .env.')
    if not MAIL_SERVER:
        raise RuntimeError('MAIL_SERVER is not configured.')

    msg = MIMEMultipart('alternative')
    msg['Subject'] = subject
    msg['From'] = MAIL_DEFAULT_SENDER or MAIL_USERNAME
    msg['To'] = to_email
    msg.attach(MIMEText(html_body, 'html', 'utf-8'))

    logger.info('Sending email → %s  via %s:%s', to_email, MAIL_SERVER, MAIL_PORT)

    if MAIL_USE_SSL:
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(MAIL_SERVER, MAIL_PORT, context=ctx) as srv:
            srv.login(MAIL_USERNAME, MAIL_PASSWORD)
            srv.sendmail(msg['From'], [to_email], msg.as_string())
    else:
        with smtplib.SMTP(MAIL_SERVER, MAIL_PORT, timeout=15) as srv:
            srv.ehlo()
            if MAIL_USE_TLS:
                srv.starttls(context=ssl.create_default_context())
                srv.ehlo()
            srv.login(MAIL_USERNAME, MAIL_PASSWORD)
            srv.sendmail(msg['From'], [to_email], msg.as_string())


# ──────────────────────────────────────────────────────────────
# Test email
# ──────────────────────────────────────────────────────────────

def send_test_email(app: Flask, to_email: str, username: str) -> Tuple[bool, str]:
    """Verify SMTP config by sending a test email to the host."""
    if not MAIL_ENABLED:
        return False, 'Email is disabled. Set MAIL_ENABLED=True in your .env file.'
    if not MAIL_USERNAME or not MAIL_PASSWORD:
        return False, 'MAIL_USERNAME and MAIL_PASSWORD must be set in .env.'
    html = f"""
    <html><body style="font-family:Arial,sans-serif;padding:24px;">
      <h2 style="color:#1a73e8;">✅ Email is working!</h2>
      <p>Hello <strong>{username}</strong>,</p>
      <p>This confirms that <strong>{APP_NAME}</strong> can send emails from your SMTP account.</p>
      <p style="color:#5f6368;font-size:12px;">Sent at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </body></html>"""
    try:
        _send_smtp_email(to_email, f'[{APP_NAME}] Test Email — SMTP Working ✅', html)
        return True, 'Email sent successfully.'
    except Exception as e:
        logger.error('Test email failed (%s)', type(e).__name__)
        return False, 'Email could not be sent. Check SMTP settings and try again.'


def send_password_reset_email(to_email: str, reset_url: str) -> None:
    """Send a password reset link without logging or persisting its token."""
    safe_app_name = escape(APP_NAME)
    safe_reset_url = escape(reset_url, quote=True)
    html = f"""
    <!DOCTYPE html>
    <html><body style="font-family:Arial,sans-serif;padding:24px;">
      <h2>{safe_app_name} password reset</h2>
      <p>Use this link to choose a new password. It expires in 30 minutes.</p>
      <p><a href="{safe_reset_url}">Reset password</a></p>
      <p>If you did not request this, ignore this email.</p>
    </body></html>"""
    _send_smtp_email(
        to_email,
        f'[{APP_NAME}] Password reset',
        html,
    )


# ──────────────────────────────────────────────────────────────
# 1. Student notification — quiz published
# ──────────────────────────────────────────────────────────────

def _build_student_notification_html(quiz_title: str, classroom_name: str,
                                      host_name: str, published_at: str) -> str:
    return f"""
    <!DOCTYPE html>
    <html>
    <head><meta charset="UTF-8">
    <style>
      body{{font-family:Arial,sans-serif;color:#202124;line-height:1.6;margin:0;padding:0;}}
      .wrap{{max-width:600px;margin:0 auto;padding:20px;}}
      .header{{background:#1a73e8;color:white;padding:24px 20px;border-radius:8px 8px 0 0;}}
      .body{{background:#f8f9fa;padding:24px 20px;border-radius:0 0 8px 8px;}}
      .btn{{display:inline-block;margin-top:16px;padding:12px 28px;background:#1a73e8;
            color:white;text-decoration:none;border-radius:6px;font-weight:bold;}}
      .footer{{color:#80868b;font-size:12px;margin-top:20px;}}
    </style>
    </head>
    <body>
    <div class="wrap">
      <div class="header">
        <h1 style="margin:0;font-size:22px;">📝 New Quiz Available!</h1>
        <p style="margin:6px 0 0;opacity:.85;">{APP_NAME} · {classroom_name}</p>
      </div>
      <div class="body">
        <p>Hello,</p>
        <p>Your instructor <strong>{host_name}</strong> has published a new quiz in
           <strong>{classroom_name}</strong>:</p>
        <table style="width:100%;border-collapse:collapse;margin:16px 0;">
          <tr>
            <td style="padding:8px 12px;background:#e8f0fe;font-weight:bold;border-radius:4px 0 0 4px;width:35%;">Quiz</td>
            <td style="padding:8px 12px;background:#fff;border-radius:0 4px 4px 0;">{quiz_title}</td>
          </tr>
          <tr>
            <td style="padding:8px 12px;background:#e8f0fe;font-weight:bold;border-radius:4px 0 0 4px;">Published at</td>
            <td style="padding:8px 12px;background:#fff;border-radius:0 4px 4px 0;">{published_at}</td>
          </tr>
        </table>
        <p>Log in to <strong>{APP_NAME}</strong> and navigate to <em>{classroom_name}</em> to attempt the quiz.</p>
        <p class="footer">You received this because you are a member of {classroom_name}.</p>
      </div>
    </div>
    </body></html>"""


def notify_students_quiz_published(app: Flask, quiz_id: int, classroom_id: int) -> None:
    """Send a quiz-published notification to every classroom member (background thread)."""
    if not MAIL_ENABLED:
        return

    def _task():
        try:
            with app.app_context():
                with get_db() as conn:
                    cur = conn.cursor()
                    cur.execute(
                        'SELECT title, published_at FROM quizzes WHERE id = ?', (quiz_id,)
                    )
                    quiz = cur.fetchone()
                    if not quiz:
                        return
                    cur.execute(
                        'SELECT id, name FROM classrooms WHERE id = ?', (classroom_id,)
                    )
                    classroom = cur.fetchone()
                    cur.execute(
                        '''SELECT u.email, u.username
                           FROM classroom_members m
                           JOIN users u ON u.id = m.user_id
                           WHERE m.classroom_id = ?''',
                        (classroom_id,)
                    )
                    members = cur.fetchall()
                    cur.execute(
                        'SELECT username FROM users WHERE id = (SELECT host_id FROM classrooms WHERE id = ?)',
                        (classroom_id,)
                    )
                    host = cur.fetchone()

                quiz_title = quiz['title']
                classroom_name = classroom['name']
                host_name = host['username'] if host else 'Your instructor'
                published_at = quiz['published_at'] or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                subject = f'[{APP_NAME}] New Quiz: {quiz_title} — {classroom_name}'
                html = _build_student_notification_html(quiz_title, classroom_name, host_name, published_at)

                sent, failed = 0, 0
                for member in members:
                    if not member['email']:
                        continue
                    try:
                        _send_smtp_email(member['email'], subject, html)
                        sent += 1
                        logger.info('Student notified: %s (quiz_id=%s)', member['email'], quiz_id)
                    except Exception as exc:
                        failed += 1
                        logger.warning(
                            'Failed to notify %s (%s)',
                            member['email'],
                            type(exc).__name__,
                        )
                logger.info('Student notifications done — sent=%s failed=%s (quiz_id=%s)', sent, failed, quiz_id)
        except Exception:
            logger.exception('notify_students_quiz_published task failed')

    Thread(target=_task, daemon=True).start()


# ──────────────────────────────────────────────────────────────
# 2. Host report — after student submits quiz
# ──────────────────────────────────────────────────────────────

def _score_pct(score: int, total: int) -> float:
    return round((score / total) * 100, 1) if total else 0.0


def _enrich_performers(scores: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    enriched = [
        {**r, 'percentage': _score_pct(r.get('score', 0), r.get('total_questions') or 0)}
        for r in scores
    ]
    return enriched[:5], list(reversed(enriched[-5:])) if enriched else []


def _topic_insights(breakdown: List[Dict]) -> Dict:
    if not breakdown:
        return {'most_difficult_topic': None, 'easiest_topic': None, 'overall_class_performance': 0.0}
    srt = sorted(breakdown, key=lambda t: t.get('accuracy_pct', 0))
    total_questions = sum(t.get('total', 0) for t in breakdown)
    total_cor = sum(t.get('correct', 0) for t in breakdown)
    return {
        'most_difficult_topic': srt[0],
        'easiest_topic': srt[-1],
        'overall_class_performance': (
            round((total_cor / total_questions) * 100, 1)
            if total_questions else 0.0
        ),
    }


def _build_host_report_payload(cur, quiz_id: int, classroom_id: int, host_id: int) -> Dict:
    report = get_quiz_report(cur, quiz_id) or generate_or_update_quiz_report(cur, quiz_id, classroom_id, host_id)
    scores = _quiz_attempt_scores(cur, quiz_id)
    top, bottom = _enrich_performers(scores)
    breakdown = report.get('topic_breakdown') or []
    insights = _topic_insights(breakdown)
    cur.execute('SELECT title, published_at FROM quizzes WHERE id = ?', (quiz_id,))
    quiz_row = dict(cur.fetchone())
    total_q = report.get('total_questions') or (scores[0]['total_questions'] if scores else 0)
    average_score_percentage = (
        round(
            sum(_score_pct(score['score'], score['total_questions']) for score in scores)
            / len(scores),
            1,
        )
        if scores else 0.0
    )
    highest_score_percentage = (
        _score_pct(scores[0]['score'], scores[0]['total_questions'])
        if scores else 0.0
    )
    lowest_score_percentage = (
        _score_pct(scores[-1]['score'], scores[-1]['total_questions'])
        if scores else 0.0
    )
    return {
        **report,
        'quiz_date_time': quiz_row.get('published_at') or report.get('generated_at'),
        'top_performers': top,
        'bottom_performers': bottom,
        'topic_breakdown': breakdown,
        'topic_insights': insights,
        'average_score_percentage': average_score_percentage,
        'highest_score_percentage': highest_score_percentage,
        'lowest_score_percentage': lowest_score_percentage,
        'total_questions': total_q,
    }


def _build_host_report_html(payload: Dict, trigger_reason: str) -> str:
    def _rows(performers):
        if not performers:
            return '<tr><td colspan="3" style="color:#888;">No submissions yet</td></tr>'
        return ''.join(
            f"<tr><td>{p['username']}</td><td>{p['score']}/{p['total_questions']}</td>"
            f"<td>{p['percentage']}%</td></tr>"
            for p in performers
        )

    def _topic_rows(breakdown):
        if not breakdown:
            return '<tr><td colspan="4" style="color:#888;">No data</td></tr>'
        return ''.join(
            f"<tr><td>{t['topic']}</td><td>{t['attempted']} / {t['total']}</td>"
            f"<td>{t['accuracy_pct']}%</td><td>{t['classification']}</td></tr>"
            for t in breakdown
        )

    insights = payload.get('topic_insights') or {}
    h = insights.get('most_difficult_topic')
    e = insights.get('easiest_topic')
    trigger_label = {
        'deadline_120min': '120 minutes after quiz was published',
        'all_submitted': 'All students submitted',
        'startup_recovery': 'Recovered after server restart',
    }.get(trigger_reason, trigger_reason)

    return f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<style>
  body{{font-family:Arial,sans-serif;color:#202124;line-height:1.5;margin:0;padding:0;}}
  .wrap{{max-width:680px;margin:0 auto;padding:20px;}}
  .header{{background:#1a73e8;color:white;padding:22px 20px;border-radius:8px 8px 0 0;}}
  .section{{background:#f8f9fa;padding:16px 18px;margin:14px 0;border-radius:8px;}}
  table{{width:100%;border-collapse:collapse;margin-top:10px;}}
  th,td{{border:1px solid #dadce0;padding:8px 10px;text-align:left;}}
  th{{background:#e8f0fe;}}
  .kv{{display:flex;gap:8px;flex-wrap:wrap;margin-top:6px;}}
  .kv p{{background:white;border:1px solid #dadce0;border-radius:6px;padding:8px 14px;margin:4px 0;min-width:150px;}}
  .footer{{color:#80868b;font-size:12px;margin-top:20px;}}
</style>
</head><body>
<div class="wrap">
  <div class="header">
    <h1 style="margin:0;font-size:22px;">📊 Quiz Summary Report</h1>
    <p style="margin:6px 0 0;opacity:.85;">{APP_NAME}</p>
  </div>
  <div class="section">
    <p><strong>Classroom:</strong> {payload.get('classroom_name','')}</p>
    <p><strong>Quiz:</strong> {payload.get('quiz_name','')}</p>
    <p><strong>Published at:</strong> {payload.get('quiz_date_time','')}</p>
    <p><strong>Report triggered by:</strong> {trigger_label}</p>
  </div>
  <div class="section">
    <h3 style="margin-top:0;">Overview</h3>
    <div class="kv">
      <p><strong>Total Students</strong><br>{payload.get('total_students',0)}</p>
      <p><strong>Participants</strong><br>{payload.get('total_participants',0)}</p>
      <p><strong>Attendance</strong><br>{payload.get('attendance_percentage',0)}%</p>
      <p><strong>Avg Score</strong><br>{payload.get('average_score',0)} ({payload.get('average_score_percentage',0)}%)</p>
      <p><strong>Highest</strong><br>{payload.get('highest_score',0)} ({payload.get('highest_score_percentage',0)}%)</p>
      <p><strong>Lowest</strong><br>{payload.get('lowest_score',0)} ({payload.get('lowest_score_percentage',0)}%)</p>
      <p><strong>Class Performance</strong><br>{insights.get('overall_class_performance',0)}%</p>
    </div>
  </div>
  <div class="section">
    <h3 style="margin-top:0;">🏆 Top 5 Performers</h3>
    <table><tr><th>Student</th><th>Score</th><th>%</th></tr>
    {_rows(payload.get('top_performers',[]))}</table>
  </div>
  <div class="section">
    <h3 style="margin-top:0;">📉 Bottom 5 Performers</h3>
    <table><tr><th>Student</th><th>Score</th><th>%</th></tr>
    {_rows(payload.get('bottom_performers',[]))}</table>
  </div>
  <div class="section">
    <h3 style="margin-top:0;">📚 Topic Insights</h3>
    <p><strong>Most Difficult:</strong> {f"{h['topic']} ({h['accuracy_pct']}% — {h['classification']})" if h else 'N/A'}</p>
    <p><strong>Easiest:</strong> {f"{e['topic']} ({e['accuracy_pct']}% — {e['classification']})" if e else 'N/A'}</p>
    <table><tr><th>Topic</th><th>Answered / Total</th><th>Accuracy</th><th>Level</th></tr>
    {_topic_rows(payload.get('topic_breakdown',[]))}</table>
  </div>
  <p class="footer">Auto-generated by {APP_NAME} · {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
</div>
</body></html>"""


# ──────────────────────────────────────────────────────────────
# Delivery log helpers
# ──────────────────────────────────────────────────────────────

def _host_report_already_sent(cur, quiz_id: int) -> bool:
    cur.execute(
        "SELECT 1 FROM quiz_email_deliveries WHERE quiz_id = ? AND status = 'sent'",
        (quiz_id,),
    )
    return cur.fetchone() is not None


def _log_delivery(cur, quiz_id: int, classroom_id: int, report_id: Optional[int],
                  trigger: str, recipient: str, status: str,
                  error: Optional[str] = None, retry: int = 0) -> None:
    cur.execute('''
        INSERT INTO quiz_email_deliveries
            (quiz_id, classroom_id, report_id, trigger_reason, recipient_email,
             status, error_message, retry_count, sent_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?,
                CASE WHEN ? = 'sent' THEN CURRENT_TIMESTAMP ELSE NULL END)
        ON CONFLICT(quiz_id) DO UPDATE SET
            report_id      = excluded.report_id,
            trigger_reason = excluded.trigger_reason,
            recipient_email= excluded.recipient_email,
            status         = excluded.status,
            error_message  = excluded.error_message,
            retry_count    = excluded.retry_count,
            sent_at = CASE WHEN excluded.status = 'sent'
                           THEN CURRENT_TIMESTAMP
                           ELSE quiz_email_deliveries.sent_at END
    ''', (quiz_id, classroom_id, report_id, trigger, recipient,
          status, error, retry, status))


# ──────────────────────────────────────────────────────────────
# Send host report
# ──────────────────────────────────────────────────────────────

def _send_host_report(app: Flask, quiz_id: int, classroom_id: int, trigger: str) -> bool:
    """Build and send the quiz summary report to the host. Thread-safe, idempotent."""
    if not MAIL_ENABLED:
        return False

    with app.app_context():
        with _send_lock:
            with get_db() as conn:
                cur = conn.cursor()
                if _host_report_already_sent(cur, quiz_id):
                    logger.info('Host report already sent for quiz_id=%s', quiz_id)
                    return False

                cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
                room = cur.fetchone()
                if not room:
                    return False
                host_id = room['host_id']

                cur.execute('SELECT email, username FROM users WHERE id = ?', (host_id,))
                host = cur.fetchone()
                if not host or not host['email']:
                    return False

                recipient = host['email']
                _log_delivery(cur, quiz_id, classroom_id, None, trigger, recipient, 'pending')

                try:
                    payload = _build_host_report_payload(cur, quiz_id, classroom_id, host_id)
                    subject = f"[{APP_NAME}] Quiz Report: {payload.get('quiz_name')} — {payload.get('classroom_name')}"
                    html = _build_host_report_html(payload, trigger)

                    last_err = None
                    for attempt_no in range(2):
                        try:
                            _send_smtp_email(recipient, subject, html)
                            _log_delivery(cur, quiz_id, classroom_id,
                                          payload.get('report_id'), trigger,
                                          recipient, 'sent', retry=attempt_no)
                            logger.info('Host report sent → %s (quiz_id=%s trigger=%s)',
                                        recipient, quiz_id, trigger)
                            return True
                        except Exception as exc:
                            last_err = type(exc).__name__
                            logger.warning(
                                'Attempt %s failed quiz_id=%s (%s)',
                                attempt_no + 1,
                                quiz_id,
                                type(exc).__name__,
                            )

                    _log_delivery(cur, quiz_id, classroom_id, None, trigger,
                                  recipient, 'failed', last_err, retry=1)
                    return False

                except Exception as exc:
                    _log_delivery(cur, quiz_id, classroom_id, None, trigger,
                                  recipient, 'failed', type(exc).__name__)
                    return False


def _run_host_report(app: Flask, quiz_id: int, classroom_id: int, trigger: str) -> None:
    try:
        _send_host_report(app, quiz_id, classroom_id, trigger)
    except Exception:
        logger.exception('Host report task crashed quiz_id=%s', quiz_id)


# ──────────────────────────────────────────────────────────────
# Public hooks called from app.py
# ──────────────────────────────────────────────────────────────

def on_quiz_published(app: Flask, quiz_id: int, classroom_id: int) -> None:
    """
    Called when a quiz is published (first time or re-published).
    → Notifies all students by email.
    → Schedules host summary report for 120 minutes later.
    """
    if not MAIL_ENABLED:
        return

    # 1. Notify students
    notify_students_quiz_published(app, quiz_id, classroom_id)

    # 2. Schedule host report in 120 min — cancel any previous timer first
    existing = _host_report_timers.pop(quiz_id, None)
    if existing:
        existing.cancel()

    timer = Timer(
        HOST_REPORT_DELAY_SECONDS,
        _run_host_report,
        args=(app, quiz_id, classroom_id, 'deadline_120min'),
    )
    timer.daemon = True
    _host_report_timers[quiz_id] = timer
    timer.start()
    logger.info(
        'Host report scheduled in %.0f min for quiz_id=%s', HOST_REPORT_DELAY_SECONDS / 60, quiz_id
    )


def on_quiz_submitted(app: Flask, quiz_id: int, classroom_id: int) -> None:
    """
    Called after every student submission.
    → If all classroom members have now submitted, send host report immediately.
    """
    if not MAIL_ENABLED:
        return

    def _check():
        try:
            with app.app_context():
                with get_db() as conn:
                    cur = conn.cursor()
                    cur.execute('SELECT host_id FROM classrooms WHERE id = ?', (classroom_id,))
                    room = cur.fetchone()
                    if not room:
                        return
                    should_send, reason = should_send_quiz_email(
                        cur, quiz_id, classroom_id, room['host_id']
                    )
                    if should_send:
                        # Cancel the 120-min timer — sending now instead
                        t = _host_report_timers.pop(quiz_id, None)
                        if t:
                            t.cancel()
                        _send_host_report(app, quiz_id, classroom_id, reason or 'all_submitted')
        except Exception:
            logger.exception('on_quiz_submitted check failed quiz_id=%s', quiz_id)

    Thread(target=_check, daemon=True).start()


def recover_pending_quiz_emails(app: Flask) -> None:
    """
    On server start: re-send any quiz report emails that were pending/failed,
    and re-schedule the 120-min timer for recently published quizzes whose
    deadline hasn't passed yet.
    """
    if not MAIL_ENABLED:
        logger.info('Email disabled — skipping recovery.')
        return

    with app.app_context():
        with get_db() as conn:
            cur = conn.cursor()
            # Quizzes that never got a report email
            cur.execute('''
                SELECT q.id AS quiz_id, q.classroom_id, q.published_at, c.host_id
                FROM quizzes q
                JOIN classrooms c ON c.id = q.classroom_id
                LEFT JOIN quiz_email_deliveries e
                       ON e.quiz_id = q.id AND e.status = 'sent'
                WHERE q.is_published = 1 AND e.id IS NULL
            ''')
            rows = cur.fetchall()

        for row in rows:
            quiz_id = row['quiz_id']
            classroom_id = row['classroom_id']
            published_at_str = row['published_at']

            # Calculate how many seconds remain until the 120-min mark
            remaining = 0.0
            if published_at_str:
                try:
                    pub = datetime.strptime(published_at_str[:19], '%Y-%m-%d %H:%M:%S')
                    elapsed = (datetime.utcnow() - pub).total_seconds()
                    remaining = HOST_REPORT_DELAY_SECONDS - elapsed
                except Exception:
                    remaining = 0.0

            if remaining > 0:
                # Deadline not reached yet — reschedule the timer
                timer = Timer(
                    remaining,
                    _run_host_report,
                    args=(app, quiz_id, classroom_id, 'deadline_120min'),
                )
                timer.daemon = True
                _host_report_timers[quiz_id] = timer
                timer.start()
                logger.info('Recovery: host report rescheduled in %.0fs for quiz_id=%s', remaining, quiz_id)
            else:
                # Deadline already passed — send now if all submitted
                with get_db() as conn:
                    cur = conn.cursor()
                    should_send, reason = should_send_quiz_email(
                        cur, quiz_id, classroom_id, row['host_id']
                    )
                if should_send:
                    Thread(
                        target=_run_host_report,
                        args=(app, quiz_id, classroom_id, reason or 'startup_recovery'),
                        daemon=True,
                    ).start()
