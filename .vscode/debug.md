## Visual Code Debugging ##

I added a keybinding to your user-level keybindings.json, which was empty before. I haven't tried it in VS Code. It isn't in the repo, so it won't show up in git.

<span style="color:orange; font-weight:600;font-family:Console; font-size:16px;">Ctrl+Alt+M</span> now opens the "Select and Start Debugging" picker. Pick Debug Llm.Trainer: make-corpus and the debugger starts.

I used the picker instead of workbench.action.debug.start. That command runs whichever config is currently selected, which might not be make-corpus. As far as I know, a keybinding can't name a specific launch config.

I didn't touch tasks.json. The task still runs without a debugger.
