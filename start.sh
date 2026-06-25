#!/bin/bash
# start.sh — Launch the movie bot with ONE command.
# Usage:  ./start.sh
# It starts Flask, starts ngrok, then prints the exact Webhook URL to paste
# into the LINE console. Press Ctrl+C to stop everything.

# Figure out where this script lives, so it works no matter where you run it.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT=5001
VENV_PY="$PROJECT_DIR/venv/bin/python"

cd "$PROJECT_DIR" || exit 1

echo "🧹 Cleaning up any old bot instances..."
pkill -f "app.py" 2>/dev/null
pkill -f "ngrok http" 2>/dev/null
sleep 1

echo "🌶  Starting Flask server on port $PORT..."
"$VENV_PY" app.py > /tmp/moviebot_flask.log 2>&1 &
FLASK_PID=$!

printf "   waiting for Flask to load the model"
until curl -s "http://localhost:$PORT/" | grep -q "Movie bot"; do
  printf "."
  sleep 1
done
echo " ready! ✅"

echo "🌍 Starting ngrok tunnel..."
ngrok http $PORT --log=stdout > /tmp/moviebot_ngrok.log 2>&1 &
NGROK_PID=$!

printf "   waiting for ngrok public URL"
URL=""
until [ -n "$URL" ]; do
  printf "."
  sleep 1
  URL=$(curl -s http://localhost:4040/api/tunnels | "$VENV_PY" -c "import sys,json; d=json.load(sys.stdin); u=[t['public_url'] for t in d['tunnels'] if t['public_url'].startswith('https')]; print(u[0] if u else '')" 2>/dev/null)
done
echo " ready! ✅"

echo ""
echo "=================================================================="
echo "  ✅  YOUR BOT IS RUNNING"
echo ""
echo "  1) Copy this Webhook URL into the LINE console (Messaging API tab):"
echo ""
echo "         $URL/webhook"
echo ""
echo "  2) Click 'Verify' in the LINE console."
echo "  3) Message your bot on LINE!  (try: Inception, Action, Toy Story)"
echo "=================================================================="
echo ""
echo "⌨️  Leave this window open. Press Ctrl+C here to STOP the bot."

# When you press Ctrl+C, cleanly stop both Flask and ngrok.
trap 'echo ""; echo "🛑 Stopping bot..."; kill $FLASK_PID $NGROK_PID 2>/dev/null; pkill -f "app.py" 2>/dev/null; pkill -f "ngrok http" 2>/dev/null; echo "Bot stopped. 👋"; exit 0' INT TERM

# Keep the script alive so the bot keeps running.
wait
