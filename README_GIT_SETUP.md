# SST-ReID GitHub tools setup (Windows)

1. Extract the two BAT files next to `90_UPLOAD_GITHUB_WITH_GH.bat` in the already-extracted MIT-licensed SST-ReID release directory.
2. Run `00_INSTALL_GIT_AND_GITHUB_CLI.bat`. It uses Windows Package Manager (`winget`) to install Git for Windows (`Git.Git`) and GitHub CLI (`GitHub.cli`), if necessary. It neither alters the research code nor publishes anything.
3. Close the console, open a **new** Command Prompt and run `00_CHECK_GIT_SETUP.bat`.
4. If not signed in, run `gh auth login` in a terminal. Select GitHub.com, HTTPS, browser authentication.
5. If Git commit identity is missing, use your own verified details:
   `git config --global user.name "Your Name"`
   `git config --global user.email "your-address-or-GitHub-noreply-address"`
6. Before running `90_UPLOAD_GITHUB_WITH_GH.bat`, confirm rights and licensing of the original work and all bundled third-party code. A successful automatic safety scan does **not** provide that authorization.

Fallback if `winget` is missing:
- https://git-scm.com/downloads/win
- https://cli.github.com/

Documentation: https://docs.github.com/en/github-cli/github-cli/quickstart
