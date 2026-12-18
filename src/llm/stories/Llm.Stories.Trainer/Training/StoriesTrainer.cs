using Llm.Stories.Core.Training;
using System.Diagnostics;
using System.Globalization;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Trainer.Data;

namespace Llm.Stories.Trainer.Training;

public enum TrainStatus
{
   /// <summary>All steps ran; the final weights were written.</summary>
   Completed,

   /// <summary>Cancelled (Ctrl+C); a checkpoint was written. Run again with resume to continue.</summary>
   Cancelled,

   /// <summary><c>--max-minutes</c> ran out; a checkpoint was written.</summary>
   TimeLimit,

   /// <summary>A loss, gradient norm or weight was not finite. No weights file was written.</summary>
   Diverged,
}

public sealed record TrainResult(
   TrainStatus Status,
   int Step,
   double InitialValidationLoss,
   double FinalValidationLoss,
   double LastTrainLoss,
   double ElapsedSeconds,
   double TokensPerSecond,
   long PeakWorkingSetBytes,
   string? Message);

/// <summary>What happened in one step, for progress callbacks.</summary>
public sealed record StepInfo(int Step, double Loss, double GradientNorm, double LearningRate);

/// <summary>Where a run reads and writes, and the hooks around it.</summary>
public sealed class TrainRun
{
   public required StoriesConfig Config { get; init; }

   public required string TokenizerIdentity { get; init; }

   public required TokenFileReader Train { get; init; }

   public required TokenFileReader Valid { get; init; }

   public required TrainOptions Options { get; init; }

   public required IMatMul MatMul { get; init; }

   public int Threads { get; init; } = Environment.ProcessorCount;

   public required string CheckpointPath { get; init; }

   /// <summary>The final weights file, written only when the run completes.</summary>
   public required string WeightsPath { get; init; }

   /// <summary>Optional CSV with a row per report.</summary>
   public string? LogCsvPath { get; init; }

   public bool Resume { get; init; }

   public Action<string>? Log { get; init; }

   /// <summary>Called after every step. Tests cancel from here.</summary>
   public Action<StepInfo>? OnStep { get; init; }

   /// <summary>Test seam: lets a test replace the loss of a step (for example with NaN).</summary>
   public Func<int, double, double>? LossFilter { get; init; }
}

/// <summary>The training loop: sample windows, forward and backward, clip, Adam step, with reports,
/// periodic evaluation, atomic checkpoints, cancellation, a time limit and a divergence check. Windows,
/// schedule and optimizer depend only on (seed, step) and the saved state, and the multiply order is
/// fixed, so a run that is stopped and resumed equals an uninterrupted one bit for bit on one machine
/// (with the managed multiply; another CPU may differ in the last bits).</summary>
public sealed class StoriesTrainer
{
   private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

   public TrainResult Run(TrainRun run, CancellationToken cancellation = default)
   {
      ArgumentNullException.ThrowIfNull(run);
      var config = run.Config;
      var options = run.Options;
      Validate(run);

      var context = config.Context;
      var batch = options.Batch;
      var schedule = new Schedule(options.LearningRate, options.ResolvedWarmupSteps, options.Steps, options.MinLearningRateFraction);

      var model = new StoriesTransformer(run.MatMul, run.Threads);
      var backward = new StoriesBackward(run.MatMul, run.Threads);
      var activations = new StoriesActivations(config, batch, context);
      var gradients = new StoriesGradients(config);
      var inputs = new int[batch * context];
      var targets = new int[batch * context];
      var validationStarts = WindowSampler.ValidationStarts(run.Valid.Length, context, options.EvalWindows);

      StoriesWeights weights;
      var adam = new StoriesAdam(new StoriesSpec(config).Total, options.Beta1, options.Beta2, options.Epsilon);
      var startStep = 0;
      double initialValidation;
      var lastTrain = 0.0;
      var lastValidation = 0.0;
      var priorElapsed = 0.0;

      if (run.Resume)
      {
         if (!File.Exists(run.CheckpointPath))
            throw new FileNotFoundException($"Checkpoint not found: {run.CheckpointPath}. Start without --resume, or give --checkpoint.", run.CheckpointPath);

         var data = Checkpoint.Read(run.CheckpointPath);
         CheckCompatible(run, data.Header);
         weights = new StoriesWeights(config);
         data.Weights.CopyTo(weights.Data, 0);
         data.FirstMoment.CopyTo(adam.FirstMoment, 0);
         data.SecondMoment.CopyTo(adam.SecondMoment, 0);
         adam.Steps = data.Header.Step;
         startStep = data.Header.Step;
         initialValidation = data.Header.InitialValidationLoss;
         lastTrain = data.Header.LastTrainLoss;
         lastValidation = data.Header.LastValidationLoss;
         priorElapsed = data.Header.ElapsedSeconds;
         Say(run, $"resuming from step {startStep} of {options.Steps} ({run.CheckpointPath})");
      }
      else
      {
         weights = StoriesWeights.CreateRandom(config, options.Seed);
         initialValidation = Evaluate(model, weights, activations, run.Valid, validationStarts, context, batch);
         lastValidation = initialValidation;
         Say(run, string.Create(Inv, $"start: validation loss {initialValidation:F4} (uniform guess ln({config.Vocab}) = {Math.Log(config.Vocab):F4})"));
      }

      if (startStep >= options.Steps)
         Say(run, "the checkpoint is already at the last step; writing the final weights");

      var csv = OpenCsv(run);
      var clock = Stopwatch.StartNew();
      var sinceCheckpoint = Stopwatch.StartNew();
      var reportClock = Stopwatch.StartNew();
      var reportLoss = 0.0;
      var reportSteps = 0;
      var tokensPerStep = batch * context;
      long tokensThisSession = 0;
      var step = startStep;

      double Elapsed() => priorElapsed + clock.Elapsed.TotalSeconds;

      TrainResult Stop(TrainStatus status, string? message, bool writeCheckpoint)
      {
         if (writeCheckpoint)
            WriteCheckpoint(run, step, weights, adam, initialValidation, lastTrain, lastValidation, Elapsed());
         csv?.Dispose();
         var tokensPerSecond = clock.Elapsed.TotalSeconds > 0 ? tokensThisSession / clock.Elapsed.TotalSeconds : 0;
         return new TrainResult(status, step, initialValidation, lastValidation, lastTrain, Elapsed(), tokensPerSecond, Process.GetCurrentProcess().PeakWorkingSet64, message);
      }

      for (; step < options.Steps; step++)
      {
         if (cancellation.IsCancellationRequested)
         {
            Say(run, $"cancelled before step {step}; checkpoint written");
            return Stop(TrainStatus.Cancelled, "cancelled", writeCheckpoint: true);
         }

         if (options.MaxMinutes is { } limit && clock.Elapsed.TotalMinutes >= limit)
         {
            Say(run, $"time limit of {limit.ToString(Inv)} minutes reached before step {step}; checkpoint written");
            return Stop(TrainStatus.TimeLimit, "time limit", writeCheckpoint: true);
         }

         WindowSampler.FillBatch(run.Train, options.Seed, step, batch, context, inputs, targets);
         var loss = backward.LossAndGradients(model, weights, inputs, targets, batch, context, activations, gradients);
         if (run.LossFilter is not null)
            loss = run.LossFilter(step, loss);

         if (!double.IsFinite(loss))
            return Diverge($"The loss is not finite at step {step}.", writeCheckpoint: true);

         var norm = GradientClip.Apply(gradients, options.ClipNorm);
         if (!double.IsFinite(norm))
            return Diverge($"The gradient norm is not finite at step {step}.", writeCheckpoint: true);

         var rate = schedule.At(step);
         adam.Step(weights, gradients, rate);
         if (!AllFinite(weights.Data))
            return Diverge($"A weight is not finite after step {step}.", writeCheckpoint: false);

         lastTrain = loss;
         reportLoss += loss;
         reportSteps++;
         tokensThisSession += tokensPerStep;
         run.OnStep?.Invoke(new StepInfo(step, loss, norm, rate));

         var done = step + 1;
         var evaluate = done % options.EvalEvery == 0 || done == options.Steps;
         if (evaluate)
            lastValidation = Evaluate(model, weights, activations, run.Valid, validationStarts, context, batch);

         if (done % options.LogEvery == 0 || evaluate)
         {
            var seconds = reportClock.Elapsed.TotalSeconds;
            var tokensPerSecond = seconds > 0 ? reportSteps * tokensPerStep / seconds : 0;
            var meanLoss = reportLoss / reportSteps;
            Report(run, csv, done, rate, meanLoss, norm, tokensPerSecond, Elapsed(), evaluate ? lastValidation : null);
            reportLoss = 0;
            reportSteps = 0;
            reportClock.Restart();
         }

         if (sinceCheckpoint.Elapsed.TotalMinutes >= options.CheckpointMinutes && done < options.Steps)
         {
            WriteCheckpoint(run, done, weights, adam, initialValidation, lastTrain, lastValidation, Elapsed());
            sinceCheckpoint.Restart();
         }
      }

      // Finished: final weights (atomically), then a final checkpoint at the last step.
      WriteWeights(run, weights);
      var result = Stop(TrainStatus.Completed, null, writeCheckpoint: true);
      Say(run, string.Create(Inv, $"done: {options.Steps} steps, validation loss {result.FinalValidationLoss:F4} (start {initialValidation:F4}, uniform guess {Math.Log(config.Vocab):F4})"));
      Say(run, string.Create(Inv, $"weights written to {run.WeightsPath}"));
      return result;

      TrainResult Diverge(string message, bool writeCheckpoint)
      {
         Say(run, message + " No weights file was written.");
         if (writeCheckpoint)
            Say(run, "The state before this step is saved in the checkpoint; try a lower learning rate with --resume.");
         return Stop(TrainStatus.Diverged, message, writeCheckpoint);
      }
   }

   /// <summary>Mean loss over the fixed validation windows (forward pass only, in batches that fit the
   /// activation buffer).</summary>
   public static double Evaluate(StoriesTransformer model, StoriesWeights weights, StoriesActivations activations, TokenFileReader tokens,
      long[] starts, int context, int maxBatch)
   {
      var total = 0.0;
      var inputs = new int[maxBatch * context];
      var targets = new int[maxBatch * context];
      for (var offset = 0; offset < starts.Length; offset += maxBatch)
      {
         var count = Math.Min(maxBatch, starts.Length - offset);
         for (var i = 0; i < count; i++)
            WindowSampler.FillWindow(tokens, starts[offset + i], context, inputs.AsSpan(i * context, context), targets.AsSpan(i * context, context));

         var logits = model.Forward(weights, inputs.AsSpan(0, count * context), count, context, activations);
         total += StoriesTransformer.Loss(logits, targets.AsSpan(0, count * context), weights.Config.Vocab) * count * context;
      }

      return total / (starts.Length * context);
   }

   private static void Validate(TrainRun run)
   {
      var problems = new List<string>(run.Config.Problems());
      problems.AddRange(run.Options.Problems(run.Config));
      if (run.Train.Info.TokenizerIdentity != run.TokenizerIdentity || run.Valid.Info.TokenizerIdentity != run.TokenizerIdentity)
         problems.Add("the token files were made with a different tokenizer than the one in use.");
      if (run.Config.Vocab != run.Train.Info.VocabSize)
         problems.Add($"the config vocabulary ({run.Config.Vocab}) is not the tokenizer's ({run.Train.Info.VocabSize}).");
      if (run.Train.Length < run.Config.Context + 1)
         problems.Add($"the training token file has {run.Train.Length} tokens, fewer than one window of {run.Config.Context + 1}.");
      if (run.Valid.Length < run.Config.Context + 1)
         problems.Add($"the validation token file has {run.Valid.Length} tokens, fewer than one window of {run.Config.Context + 1}.");
      if (problems.Count > 0)
         throw new ArgumentException(string.Join(" ", problems));
   }

   private static void CheckCompatible(TrainRun run, CheckpointHeader header)
   {
      var problems = new List<string>();
      if (!header.Config.Equals(run.Config))
         problems.Add($"config: checkpoint has {header.Config}, command has {run.Config}");
      if (header.TokenizerIdentity != run.TokenizerIdentity)
         problems.Add($"tokenizer identity: checkpoint has {header.TokenizerIdentity}, command has {run.TokenizerIdentity}");
      problems.AddRange(run.Options.MathDifferences(header.Options));
      if (problems.Count > 0)
         throw new InvalidDataException($"The checkpoint {run.CheckpointPath} does not match this run. " + string.Join("; ", problems) + ".");
   }

   private static void WriteCheckpoint(TrainRun run, int step, StoriesWeights weights, StoriesAdam adam, double initial, double lastTrain, double lastValidation, double elapsed)
   {
      var header = new CheckpointHeader(step, run.Options.Seed, run.Options, run.Config, run.TokenizerIdentity, initial, lastTrain, lastValidation, elapsed);
      Checkpoint.Write(run.CheckpointPath, header, weights, adam);
   }

   private static void WriteWeights(TrainRun run, StoriesWeights weights)
   {
      // Atomic: a failed write never replaces an older weights file with half a file.
      var temp = run.WeightsPath + ".tmp";
      weights.Save(temp, run.TokenizerIdentity);
      File.Move(temp, run.WeightsPath, overwrite: true);
   }

   private static bool AllFinite(float[] values)
   {
      foreach (var v in values)
         if (!float.IsFinite(v))
            return false;
      return true;
   }

   private static StreamWriter? OpenCsv(TrainRun run)
   {
      if (run.LogCsvPath is null)
         return null;

      var directory = Path.GetDirectoryName(Path.GetFullPath(run.LogCsvPath));
      if (!string.IsNullOrEmpty(directory))
         Directory.CreateDirectory(directory);

      var exists = run.Resume && File.Exists(run.LogCsvPath);
      var writer = new StreamWriter(run.LogCsvPath, append: exists) { AutoFlush = true };
      if (!exists)
         writer.WriteLine("step,learning_rate,train_loss,grad_norm,tokens_per_second,elapsed_seconds,validation_loss");
      return writer;
   }

   private static void Report(TrainRun run, StreamWriter? csv, int step, double rate, double trainLoss, double norm, double tokensPerSecond, double elapsed, double? validation)
   {
      var time = TimeSpan.FromSeconds(elapsed).ToString(@"hh\:mm\:ss", Inv);
      var line = string.Create(Inv, $"step {step}/{run.Options.Steps}  lr {rate:0.0000e+0}  train {trainLoss:F4}  grad {norm:F3}  {tokensPerSecond:N0} tok/s  elapsed {time}");
      if (validation is { } v)
         line += string.Create(Inv, $"  validation {v:F4}");
      Say(run, line);

      csv?.WriteLine(string.Create(Inv, $"{step},{rate:R},{trainLoss:R},{norm:R},{tokensPerSecond:F1},{elapsed:F1},{(validation is { } x ? x.ToString("R", Inv) : string.Empty)}"));
   }

   private static void Say(TrainRun run, string message) => run.Log?.Invoke(message);
}
