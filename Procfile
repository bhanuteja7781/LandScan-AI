web: python manage.py migrate --noinput && python manage.py collectstatic --noinput && gunicorn cadastral_ai.wsgi:application --bind 0.0.0.0:$PORT --workers 2 --timeout 300
