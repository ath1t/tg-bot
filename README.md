# Claude ↔ Telegram Bridge

A Telegram bot that bridges messages to **Claude (Anthropic API)** and returns responses back to Telegram.

## Features

- 💬 **Seamless chat** - Send any message, get Claude's response
- 🧠 **Conversation history** - Maintains context per chat (last 20 messages)
- ⚡ **Streaming responses** - See Claude's response token-by-token in real-time
- 🎛️ **Inline controls** - Clear history, view help via buttons
- 🔒 **Secure** - API keys stored in `.env` (not committed)
- 📱 **Works in groups** - Mention the bot in group chats

## Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome screen & clear history |
| `/help` | Show help message |
| `/clear` | Clear conversation history |
| `/model` | Show current Claude model |

## Setup

### 1. Create a Telegram Bot
- Open Telegram and search for `@BotFather`
- Send `/newbot` and follow instructions
- Copy the **bot token**

### 2. Get Anthropic API Key
- Go to [https://console.anthropic.com/](https://console.anthropic.com/)
- Create an API key
- Copy the key

### 3. Configure
```bash
cd tg-bot
cp .env.example .env
# Edit .env and add your BOT_TOKEN and ANTHROPIC_API_KEY
```

### 4. Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 5. Run the Bot
```bash
python bot.py
```

## Project Structure

```
tg-bot/
├── bot.py              # Main bot code with Claude integration
├── requirements.txt    # Python dependencies
├── .env.example        # Environment template
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `BOT_TOKEN` | Yes | Telegram bot token from @BotFather |
| `ANTHROPIC_API_KEY` | Yes | Anthropic API key from console.anthropic.com |

## Configuration

The bot uses **Claude Opus 5.5** (`claude-opus-5-5`) by default. To change the model, edit the `MODEL` constant in `bot.py`.

Supported models:
- `claude-opus-5-5` (default, most capable)
- `claude-sonnet-5-5` (faster, cheaper)
- `claude-haiku-5-5` (fastest, cheapest)
- `claude-fable-5-2` (most capable, higher cost)

## Usage in Groups

1. Add the bot to a group
2. Make it an admin (optional, for reading all messages)
3. Mention the bot: `@yourbotname Hello!`
4. The bot will reply with Claude's response

## Rate Limits

- Telegram: 30 messages/second per chat
- Anthropic: Varies by plan (check your Anthropic console)

The bot includes basic error handling for rate limits.

## License

MIT