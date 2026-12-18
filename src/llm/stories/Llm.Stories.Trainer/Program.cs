using Llm.Stories.Trainer;

// Ctrl+C stops training at the next step and writes a checkpoint instead of killing the process.
using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) =>
{
   e.Cancel = true;
   cancellation.Cancel();
};

return Cli.Run(args, Console.Out, Console.Error, cancellation.Token);
