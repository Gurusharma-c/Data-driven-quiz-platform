# config.py - Application configuration
# Suitable for college project and local development

import os

# Base directory of the application
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# SQLite database path (persistent file for data storage)
DATABASE = os.path.join(BASE_DIR, 'quiz_classroom.db')

# Secret key must be supplied by the deployment environment.
SECRET_KEY = os.environ.get('SECRET_KEY')
if not SECRET_KEY or len(SECRET_KEY) < 32:
    raise RuntimeError('SECRET_KEY must be set to at least 32 characters.')

# Session configuration
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = 'Lax'
FLASK_DEBUG = os.environ.get('FLASK_DEBUG', 'false').strip().lower() in {
    '1', 'true', 'yes', 'on',
}
SESSION_COOKIE_SECURE = not FLASK_DEBUG
QUIZ_TIMER_GRACE_SECONDS = int(os.environ.get('QUIZ_TIMER_GRACE_SECONDS', '5'))
if not 0 <= QUIZ_TIMER_GRACE_SECONDS <= 30:
    raise RuntimeError('QUIZ_TIMER_GRACE_SECONDS must be between 0 and 30.')

# SMTP email reporting (see .env.example)
MAIL_ENABLED = os.environ.get('MAIL_ENABLED', 'False').lower() == 'true'
MAIL_SERVER = os.environ.get('MAIL_SERVER', 'smtp.gmail.com')
MAIL_PORT = int(os.environ.get('MAIL_PORT', '587'))
MAIL_USE_TLS = os.environ.get('MAIL_USE_TLS', 'True').lower() == 'true'
MAIL_USE_SSL = os.environ.get('MAIL_USE_SSL', 'False').lower() == 'true'
MAIL_USERNAME = os.environ.get('MAIL_USERNAME', '')
MAIL_PASSWORD = os.environ.get('MAIL_PASSWORD', '')
MAIL_DEFAULT_SENDER = os.environ.get('MAIL_DEFAULT_SENDER', 'noreply@quizclassroom.local')
APP_NAME = os.environ.get('APP_NAME', 'Quiz Classroom')

