#!/bin/bash
# stop.sh — Stop the movie bot with ONE command.
# Usage:  ./stop.sh
# Use this if you started the bot in the background, or just want to be sure
# Flask and ngrok are fully shut down.

echo "🛑 Stopping the movie bot..."
pkill -f "app.py" 2>/dev/null && echo "   Flask stopped." || echo "   Flask was not running."
pkill -f "ngrok http" 2>/dev/null && echo "   ngrok stopped." || echo "   ngrok was not running."
echo "Done. 👋"
