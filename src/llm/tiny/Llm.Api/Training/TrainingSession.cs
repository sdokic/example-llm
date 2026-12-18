using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Trainer.Corpus;
using Llm.Trainer.Training;
using Microsoft.AspNetCore.SignalR;

namespace Llm.Api.Training;

/// <summary>The function that trains. Replaceable so tests can supply one that blocks or diverges.</summary>
public delegate TrainResult TrainRun(
    ModelConfig config, CorpusData training, CorpusData validation, TrainOptions options,
    Action<TrainProgress>? progress, CancellationToken cancellationToken);

/// <summary>
/// Runs one training at a time on a private copy of the model (the trainer creates its own weights), and turns it into a stream
/// of events. It does no model math: the trainer trains, <c>Llm.Core</c> samples. Two streams share the run rules (validation,
/// corpus, one process-wide slot, cancellation): <see cref="Run"/> (the original combined events) and <see cref="RunLive"/>
/// (separate progress and snapshots, case 015).
/// </summary>
public sealed class TrainingSession
{
    public const string SamplePrompt = "the ";
    public const int SampleLength = 40;
    public const float SampleTemperature = 0.7f;
    public const int SampleTopK = 5;
    public const string BusyMessage = "A training run is already in progress. Stop it or wait for it to finish, then try again.";

    /// <summary>A live snapshot between the first and the last needs at least this many optimizer steps since the previous one...</summary>
    public const int SnapshotMinSteps = 250;

    /// <summary>...and at least this many seconds of training time.</summary>
    public const int SnapshotMinSeconds = 1;

    private const double ValidationFraction = 0.1;
    private const int ChannelCapacity = 4;

    private readonly ModelService _model;
    private readonly IConfiguration _configuration;
    private readonly IHostEnvironment _environment;
    private readonly TrainRun _run;
    private readonly TimeProvider _time;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private long _snapshotsBuilt;

    public TrainingSession(
        ModelService model, IConfiguration configuration, IHostEnvironment environment, TrainRun? run = null, TimeProvider? time = null)
    {
        _model = model;
        _configuration = configuration;
        _environment = environment;
        _run = run ?? TrainingLoop.Train;
        _time = time ?? TimeProvider.System;
    }

    /// <summary>How many live snapshots (a tensor copy plus a generated sample) were built so far. For tests and measurements.</summary>
    public long SnapshotsBuilt => Interlocked.Read(ref _snapshotsBuilt);

    /// <summary>The original stream: every report carries losses, a sample and all tensors, and the worker waits for the consumer.</summary>
    public IAsyncEnumerable<TrainingEvent> Run(TrainRequest? request, CancellationToken cancellationToken) =>
        Execute<TrainingEvent>(request, cancellationToken, (training, validation, options, token) =>
        {
            var channel = Channel.CreateBounded<TrainingEvent>(
                new BoundedChannelOptions(ChannelCapacity) { SingleReader = true, SingleWriter = true });
            return (() => Work(training, validation, options, channel.Writer, token), channel.Reader.ReadAllAsync);
        });

    /// <summary>
    /// The live stream: lightweight progress and throttled snapshots, with replaceable intermediates in a <see cref="LiveMailbox"/>.
    /// </summary>
    public IAsyncEnumerable<LiveTrainingEvent> RunLive(TrainRequest? request, CancellationToken cancellationToken) =>
        Execute<LiveTrainingEvent>(request, cancellationToken, (training, validation, options, token) =>
        {
            var mailbox = new LiveMailbox();
            return (() => WorkLive(training, validation, options, mailbox, token), mailbox.ReadAllAsync);
        });

    private async IAsyncEnumerable<T> Execute<T>(
        TrainRequest? request,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        Func<CorpusData, CorpusData, TrainOptions, CancellationToken, (Action Work, Func<CancellationToken, IAsyncEnumerable<T>> Read)> create)
    {
        var options = TrainingValidation.Validate(request);
        if (!_gate.Wait(0, CancellationToken.None))
        {
            throw new HubException(BusyMessage);
        }

        try
        {
            var (training, validation) = LoadCorpus();
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var (work, read) = create(training, validation, options, cts.Token);
            var worker = Task.Factory.StartNew(work, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            try
            {
                await foreach (var item in read(cancellationToken))
                {
                    yield return item;
                }
            }
            finally
            {
                // Stop the loop (it checks the token at every step) and wait for it before the slot is freed.
                await cts.CancelAsync();
                await worker.ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    private void Work(
        CorpusData training, CorpusData validation, TrainOptions options, ChannelWriter<TrainingEvent> writer, CancellationToken token)
    {
        try
        {
            var config = _model.Config;
            Send(writer, new TrainingEvent(
                TrainingEvent.Started, null, options.Steps, ParameterSpec.For(config).TotalCount, training.Sentences.Count,
                validation.Sentences.Count, TrainingLoop.UniformLoss(config), null, null, null, null, null), token);

            var result = _run(config, training, validation, options, p => Send(writer, ProgressEvent(p, options.Seed), token), token);

            Send(writer, new TrainingEvent(
                TrainingEvent.Completed, options.Steps, null, null, null, null, null, null, result.TrainingLoss, result.ValidationLoss,
                null, null), token);
            writer.TryComplete();
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            writer.TryComplete();
        }
        catch (Exception e)
        {
            writer.TryComplete(ToHubException(e));
        }
    }

    private void WorkLive(
        CorpusData training, CorpusData validation, TrainOptions options, LiveMailbox mailbox, CancellationToken token)
    {
        try
        {
            var config = _model.Config;
            var clock = _time.GetTimestamp();
            long Elapsed() => (long)_time.GetElapsedTime(clock).TotalMilliseconds;

            mailbox.PublishStarted(new LiveTrainingEvent(
                LiveTrainingEvent.Started, null, 0, options.Steps, ParameterSpec.For(config).TotalCount, training.Sentences.Count,
                validation.Sentences.Count, TrainingLoop.UniformLoss(config), options.LogEvery, SnapshotMinSteps, SnapshotMinSeconds,
                null, null, null, null, null, null));

            var lastSnapshotStep = 0;
            var lastSnapshotAt = 0L;
            var result = _run(config, training, validation, options, p =>
            {
                var elapsed = Elapsed();
                mailbox.PublishProgress(LiveTrainingEvent.ProgressOf(p.Step, elapsed, p.BatchLoss, p.TrainingLoss, p.ValidationLoss));

                // The final model comes from the result, so the last callback never copies the weights a second time.
                var eligible = p.Step == 0
                    || (p.Step < options.Steps
                        && p.Step - lastSnapshotStep >= SnapshotMinSteps
                        && elapsed - lastSnapshotAt >= SnapshotMinSeconds * 1000L);
                if (eligible)
                {
                    mailbox.PublishSnapshot(Snapshot(p.Weights, p.Step, elapsed, options.Seed, final: false));
                    lastSnapshotStep = p.Step;
                    lastSnapshotAt = elapsed;
                }
            }, token);

            var finalElapsed = Elapsed();
            mailbox.Complete(
                Snapshot(result.Weights, options.Steps, finalElapsed, options.Seed, final: true),
                LiveTrainingEvent.CompletedOf(options.Steps, finalElapsed, result.TrainingLoss, result.ValidationLoss));
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            mailbox.Close();
        }
        catch (Exception e)
        {
            mailbox.Fail(ToHubException(e));
        }
    }

    private static HubException ToHubException(Exception e) => e switch
    {
        HubException h => h,
        TrainingDivergedException => new HubException(e.Message),
        _ => new HubException($"Training failed: {e.Message}"),
    };

    /// <summary>Copies the weights and generates the sample from the same state. Called inside the callback, while the weights are stable.</summary>
    private LiveTrainingEvent Snapshot(ModelWeights weights, int step, long elapsedMs, long seed, bool final)
    {
        Interlocked.Increment(ref _snapshotsBuilt);
        return LiveTrainingEvent.SnapshotOf(step, elapsedMs, SampleText(weights, seed), CopyTensors(weights), final);
    }

    private string SampleText(ModelWeights weights, long seed) =>
        SamplePrompt + string.Concat(
            Sampler.Generate(new Transformer(weights), _model.Tokenizer, SamplePrompt, SampleLength, SampleTemperature, SampleTopK, seed)
                .Select(s => s.Text));

    private static List<TensorDto> CopyTensors(ModelWeights weights) =>
        weights.Spec.Parameters
            .Select(spec =>
            {
                var tensor = weights.Get(spec.Name);
                return new TensorDto(spec.Name, (int[])tensor.Shape.Clone(), (float[])tensor.Data.Clone());
            })
            .ToList();

    /// <summary>Builds the event inside the callback: the weights are live and change as soon as the callback returns, so they are copied here.</summary>
    private TrainingEvent ProgressEvent(TrainProgress p, long seed) =>
        new(TrainingEvent.Progress, p.Step, null, null, null, null, null, p.BatchLoss, p.TrainingLoss, p.ValidationLoss,
            SampleText(p.Weights, seed), CopyTensors(p.Weights));

    // Blocks while the channel is full, so training slows to the client's pace instead of queueing weight snapshots.
    private static void Send(ChannelWriter<TrainingEvent> writer, TrainingEvent item, CancellationToken token) =>
        writer.WriteAsync(item, token).AsTask().GetAwaiter().GetResult();

    private (CorpusData Training, CorpusData Validation) LoadCorpus()
    {
        var path = ResolveCorpusPath(_configuration["Training:CorpusPath"], _environment.ContentRootPath);
        const string hint = "Create it with: dotnet run --project src/llm/tiny/Llm.Trainer -- make-corpus --seed 42 --out data/corpus.txt";
        try
        {
            var windowLength = _model.Config.ContextLength + 1;
            var (training, validation) = CorpusData.Load(path, _model.Tokenizer).Split(ValidationFraction, _model.Tokenizer);
            training.Windows(windowLength);
            validation.Windows(windowLength);
            return (training, validation);
        }
        catch (FileNotFoundException)
        {
            throw new HubException($"The corpus file was not found at '{path}'. {hint}");
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            throw new HubException($"The corpus file '{path}' could not be used: {e.Message} {hint}");
        }
    }

    /// <summary>Uses <c>Training:CorpusPath</c> if set, otherwise finds <c>data/corpus.txt</c> in a parent folder of the app.</summary>
    public static string ResolveCorpusPath(string? configured, string contentRoot)
    {
        if (!string.IsNullOrWhiteSpace(configured))
        {
            return Path.GetFullPath(configured, contentRoot);
        }

        for (var dir = new DirectoryInfo(contentRoot); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "data", "corpus.txt");
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return Path.Combine(contentRoot, "data", "corpus.txt");
    }
}
