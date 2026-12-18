# Run the apps

`.vscode/tasks.json` has three tasks. Run them from Terminal > Run Task.

- **Start API:** runs `dotnet run -c Release --project src/llm/tiny/Llm.Api --no-launch-profile --urls http://localhost:5080`. It uses Release because Debug is about ten times slower for training.
- **Start Angular:** runs `npm start` in `src/client/tiny/`, on http://localhost:4200, with the proxy.
- **Start API and Angular:** runs both in parallel, each in its own terminal panel.

The tasks do not start on their own when the folder opens.
