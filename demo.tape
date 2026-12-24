Output assets/demo.gif
Output assets/demo.mp4

Set Shell "zsh"
Set Width 1600
Set Height 920
Set FontSize 22
Set LineHeight 1.25
Set Padding 28
Set Margin 24
Set MarginFill "#6366F1"
Set BorderRadius 12
Set WindowBar Colorful
Set Theme "Catppuccin Mocha"
Set Framerate 30
Set TypingSpeed 35ms

Hide
Type "export PS1='$ ' && clear"
Enter
Sleep 300ms
Show

Type "uv run python scripts/demo_live.py --url http://127.0.0.1:8765 --pace 1.2"
Enter
Sleep 7s
Screenshot assets/demo_screenshot.png
Sleep 2s
