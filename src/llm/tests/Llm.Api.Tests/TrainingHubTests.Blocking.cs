using Llm.Api.Training;
using Llm.Core.Model;
using Llm.Trainer.Corpus;
using Llm.Trainer.Training;

namespace Llm.Api.Tests;

public sealed partial class TrainingHubTests
{
    /// <summary>A replaceable run function: blocks until its token is cancelled, runs the real trainer, or runs a custom function.</summary>
    private sealed class Blocking
    {
        public Mode Mode { get; set; } = Mode.Block;

        public TrainRun? Custom { get; init; }

        public ManualResetEventSlim Entered { get; } = new();

        public ManualResetEventSlim Ended { get; } = new();

        public TrainResult Run(
            ModelConfig config, CorpusData training, CorpusData validation, TrainOptions options,
            Action<TrainProgress>? progress, CancellationToken token)
        {
            switch (Mode)
            {
                case Mode.Real:
                    return TrainingLoop.Train(config, training, validation, options, progress, token);
                case Mode.Custom:
                    return Custom!(config, training, validation, options, progress, token);
                default:
                    Entered.Set();
                    try
                    {
                        token.WaitHandle.WaitOne();
                        token.ThrowIfCancellationRequested();
                        throw new InvalidOperationException("unreachable");
                    }
                    finally
                    {
                        Ended.Set();
                    }
            }
        }
    }
}
