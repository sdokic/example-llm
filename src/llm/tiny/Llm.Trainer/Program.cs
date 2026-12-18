using Llm.Trainer;
using Serilog;
using Serilog.Events;

// Logs go to stderr so that stdout keeps only the command's own output.
Log.Logger = new LoggerConfiguration()
    .MinimumLevel.Information()
    .WriteTo.Console(
        standardErrorFromLevel: LogEventLevel.Verbose,
        outputTemplate: "[{Timestamp:HH:mm:ss} {Level:u3}] {Message:lj}{NewLine}{Exception}")
    .CreateLogger();

try
{
  Log.Information("Llm.Trainer started: {Arguments}", string.Join(' ', args));
  var exitCode = Cli.Run(args, Console.Out, Console.Error);

  if (exitCode == 0)
    Log.Information("Llm.Trainer finished");
  else
    Log.Warning("Llm.Trainer finished with exit code {ExitCode}", exitCode);

  return exitCode;
}
catch (Exception e)
{
  Log.Fatal(e, "Llm.Trainer failed");
  return 1;
}
finally
{
  await Log.CloseAndFlushAsync();
}
