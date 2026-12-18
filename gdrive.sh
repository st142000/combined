#!/bin/bash

echo "🚀 Syncing combined engine to Google Drive..."

# The rclone sync command
rclone sync /home/priyanshu/Animation/combined gdrive:combined --exclude ".git/**" --exclude "__pycache__/**" --progress

echo "✅ Sync complete! Ready for Colab rendering."