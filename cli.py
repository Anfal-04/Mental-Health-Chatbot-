"""
cli.py  ─  Command-Line Chat Interface
=======================================
A rich, color-coded terminal interface using the `rich` library.

Usage
-----
  python cli.py
  python cli.py --model_path ./models/finetuned_chatbot
  python cli.py --no_color    # plain output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.prompt import Prompt
    from rich.rule import Rule
    from rich.style import Style
    from rich.text import Text
    RICH = True
except ImportError:
    RICH = False

from chatbot import MentalHealthChatbot
from config import CRISIS_RESOURCES, EMOTION_LABELS, MODEL_DIR

# ── Console ────────────────────────────────────────────────────────────────────
console = Console() if RICH else None


def _print(msg: str, style: str = "", markup: bool = False):
    if RICH and console:
        console.print(msg, style=style, markup=markup)
    else:
        print(msg)


def _rule(title: str = "", style: str = "green"):
    if RICH and console:
        console.print(Rule(title=title, style=style))
    else:
        print(f"\n{'─' * 50}  {title}\n")


def _panel(content: str, title: str = "", border_style: str = "green"):
    if RICH and console:
        console.print(Panel(content, title=title, border_style=border_style, padding=(0, 1)))
    else:
        print(f"\n[{title}]\n{content}\n")


# ── Welcome banner ─────────────────────────────────────────────────────────────
BANNER = r"""
  ████████╗██████╗  █████╗ ███╗   ██╗ ██████╗ ██╗   ██╗██╗██╗
     ██╔══╝██╔══██╗██╔══██╗████╗  ██║██╔═══██╗██║   ██║██║██║
     ██║   ██████╔╝███████║██╔██╗ ██║██║   ██║██║   ██║██║██║
     ██║   ██╔══██╗██╔══██║██║╚██╗██║██║▄▄ ██║██║   ██║██║██║
     ██║   ██║  ██║██║  ██║██║ ╚████║╚██████╔╝╚██████╔╝██║███████╗
     ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝ ╚══▀▀═╝  ╚═════╝ ╚═╝╚══════╝
                   Mental Health Support Companion
"""


COMMANDS = {
    "/help":      "Show available commands",
    "/clear":     "Clear conversation history",
    "/emotions":  "Show emotion summary for this session",
    "/resources": "Show crisis helpline resources",
    "/breathe":   "Guided breathing exercise",
    "/quit":      "Exit the program",
}


def show_welcome():
    if RICH and console:
        console.print(BANNER, style="bold green")
        console.print(
            Panel(
                "[bold]Welcome.[/bold] I'm here to listen, without judgment.\n"
                "Share anything on your mind — thoughts, feelings, or worries.\n"
                "Type [bold cyan]/help[/bold cyan] to see available commands.",
                title="🌿 Tranquil",
                border_style="green",
                padding=(1, 2),
            )
        )
    else:
        print(BANNER)
        print("Welcome. I'm here to listen. Type /help for commands.\n")


def show_help():
    if RICH and console:
        from rich.table import Table
        table = Table(title="Available Commands", border_style="green", show_header=True)
        table.add_column("Command",     style="bold cyan", no_wrap=True)
        table.add_column("Description", style="white")
        for cmd, desc in COMMANDS.items():
            table.add_row(cmd, desc)
        console.print(table)
    else:
        print("\nCommands:")
        for cmd, desc in COMMANDS.items():
            print(f"  {cmd:<14} {desc}")
        print()


def show_emotions(emotion_counts: dict[str, int]):
    if not emotion_counts:
        _print("No emotions logged yet.", style="dim")
        return
    if RICH and console:
        from rich.table import Table
        table = Table(title="Emotion Log — This Session", border_style="cyan")
        table.add_column("Emotion", style="bold")
        table.add_column("Count",   justify="right")
        table.add_column("Bar",     style="green")
        for emo, count in sorted(emotion_counts.items(), key=lambda x: -x[1]):
            label = EMOTION_LABELS.get(emo, emo)
            table.add_row(label, str(count), "█" * count)
        console.print(table)
    else:
        print("\nEmotion Log:")
        for emo, count in sorted(emotion_counts.items(), key=lambda x: -x[1]):
            print(f"  {emo:<14} {'█' * count}  ({count})")
        print()


def show_resources():
    lines = ["Here are some resources if you need immediate support:\n"]
    for name, contact in CRISIS_RESOURCES.items():
        lines.append(f"  • {name}: {contact}")
    _panel("\n".join(lines), title="🆘 Crisis Resources", border_style="red")


def guided_breathing():
    import time
    steps = [
        ("Inhale through your nose…",    4,  "cyan"),
        ("Hold…",                         7,  "yellow"),
        ("Exhale slowly through mouth…", 8,  "green"),
    ]
    if RICH and console:
        console.print("\n[bold]🫁  4-7-8 Breathing Exercise[/bold]\nClose your eyes when ready.\n")
    else:
        print("\n🫁  4-7-8 Breathing Exercise\n")

    for _ in range(3):       # 3 rounds
        for instruction, secs, color in steps:
            if RICH and console:
                console.print(f"  [{color}]{instruction}[/{color}]")
                for i in range(secs, 0, -1):
                    console.print(f"    {i}…", end="\r")
                    time.sleep(1)
                console.print("       ")
            else:
                print(f"  {instruction} ({secs}s)")
                time.sleep(secs)
        if RICH and console:
            console.print("  [dim]— — —[/dim]")

    if RICH and console:
        console.print("\n[green]✨  Well done. Take a moment to notice how you feel.[/green]\n")
    else:
        print("\nWell done. Take a moment to notice how you feel.\n")


# ── Main chat loop ─────────────────────────────────────────────────────────────
def run_cli(model_path: Path = MODEL_DIR):
    show_welcome()
    chatbot = MentalHealthChatbot(model_path=model_path)
    emotion_counts: dict[str, int] = {}

    _rule("Type your message below — I'm listening", style="green dim")

    while True:
        # ── Prompt ─────────────────────────────────────────────────────────
        try:
            if RICH and console:
                user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
            else:
                user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            _print("\n\nTake care of yourself. 💚\n", style="green")
            sys.exit(0)

        user_input = user_input.strip()
        if not user_input:
            continue

        # ── Built-in commands ───────────────────────────────────────────────
        match user_input.lower():
            case "/quit" | "/exit":
                _print("\nThank you for talking with me. Take good care. 💚\n", style="green bold")
                break
            case "/help":
                show_help();          continue
            case "/clear":
                chatbot.reset()
                emotion_counts.clear()
                _print("Conversation cleared.", style="dim")
                continue
            case "/emotions":
                show_emotions(emotion_counts); continue
            case "/resources":
                show_resources();     continue
            case "/breathe":
                guided_breathing();   continue

        # ── Generate response ───────────────────────────────────────────────
        if RICH and console:
            with console.status("[green]Thinking…[/green]", spinner="dots"):
                resp = chatbot.chat(user_input)
        else:
            print("…")
            resp = chatbot.chat(user_input)

        # ── Display response ────────────────────────────────────────────────
        emo_label = EMOTION_LABELS.get(resp.emotion_detected or "", f"💬 {resp.emotion_detected}")

        if RICH and console:
            console.print(
                Panel(
                    resp.text,
                    title=f"[green]🌿 Tranquil[/green]  [dim]{emo_label}[/dim]",
                    border_style="green",
                    padding=(0, 1),
                )
            )
        else:
            print(f"\nTranquil ({emo_label}):\n  {resp.text}\n")

        # ── Crisis banner ───────────────────────────────────────────────────
        if resp.is_crisis:
            if RICH and console:
                console.print(
                    Panel(
                        chatbot.format_crisis_banner(),
                        title="[bold red]🆘 Please reach out[/bold red]",
                        border_style="red",
                        padding=(1, 2),
                    )
                )
            else:
                print(chatbot.format_crisis_banner())

        # Track emotion
        emo = resp.emotion_detected or "neutral"
        emotion_counts[emo] = emotion_counts.get(emo, 0) + 1


# ── Entry point ────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Mental Health Support Chatbot — CLI")
    p.add_argument("--model_path", type=Path, default=MODEL_DIR)
    p.add_argument("--no_color", action="store_true", help="Disable rich formatting")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.no_color:
        global RICH
        RICH = False
    run_cli(model_path=args.model_path)
