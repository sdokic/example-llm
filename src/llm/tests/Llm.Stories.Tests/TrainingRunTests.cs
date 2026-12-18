using Llm.Stories.Core.Training;
using Llm.Stories.Core.Model;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Tests;

/// <summary>Whole training runs on a tiny model and a synthetic token set with a learnable pattern.</summary>
public class TrainingRunTests : IDisposable
{
   private readonly TrainingFixture _fixture = new();

   public void Dispose() => _fixture.Dispose();

   private static TrainResult Run(TrainRun run, CancellationToken token = default) => new StoriesTrainer().Run(run, token);

   [Fact]
   public void TheLossDecreasesAndTheValidationLossEndsBelowTheStartAndTheUniformGuess()
   {
      var losses = new List<double>();
      var result = Run(_fixture.Run("learn", _fixture.Options(120), onStep: s => losses.Add(s.Loss)));

      Assert.Equal(TrainStatus.Completed, result.Status);
      Assert.Equal(120, result.Step);
      Assert.True(result.FinalValidationLoss < result.InitialValidationLoss);
      Assert.True(result.FinalValidationLoss < Math.Log(TrainingFixture.Config.Vocab), "below the uniform guess");
      Assert.True(losses.TakeLast(10).Average() < losses.Take(10).Average() - 1, "training loss fell by more than 1 nat");
      Assert.True(result.TokensPerSecond > 0);
      Assert.True(result.PeakWorkingSetBytes > 0);
   }

   [Fact]
   public void ACompletedRunWritesLoadableWeightsAndAFinalCheckpoint()
   {
      var run = _fixture.Run("done", _fixture.Options(20));
      var result = Run(run);

      Assert.Equal(TrainStatus.Completed, result.Status);
      var weights = StoriesWeights.Load(run.WeightsPath, _fixture.Tokenizer.Identity);
      Assert.Equal(TrainingFixture.Config, weights.Config);
      Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(run.WeightsPath, "another tokenizer"));

      var checkpoint = Checkpoint.Read(run.CheckpointPath);
      Assert.Equal(20, checkpoint.Header.Step);
      Assert.Equal(weights.Data, checkpoint.Weights);
      Assert.Equal(_fixture.Options(20), checkpoint.Header.Options);   // the options are recorded with the run
      Assert.False(File.Exists(run.WeightsPath + ".tmp"));
   }

   [Fact]
   public void TwoRunsWithTheSameSeedAreBitIdenticalAndAnotherSeedIsNot()
   {
      Run(_fixture.Run("a", _fixture.Options(25)));
      Run(_fixture.Run("b", _fixture.Options(25)));
      Run(_fixture.Run("c", _fixture.Options(25) with { Seed = 12 }));

      Assert.Equal(File.ReadAllBytes(_fixture.Path_("a.bin")), File.ReadAllBytes(_fixture.Path_("b.bin")));
      Assert.NotEqual(File.ReadAllBytes(_fixture.Path_("a.bin")), File.ReadAllBytes(_fixture.Path_("c.bin")));
   }

   [Fact]
   public void ARunStoppedByCancellationAndResumedEqualsAnUninterruptedRun()
   {
      var options = _fixture.Options(40);
      Run(_fixture.Run("straight", options));

      // Stop after step 16 completes (the loop sees the cancellation before step 17), then resume.
      using var cancel = new CancellationTokenSource();
      var first = _fixture.Run("split", options, onStep: s => { if (s.Step == 16) cancel.Cancel(); });
      var stopped = Run(first, cancel.Token);

      Assert.Equal(TrainStatus.Cancelled, stopped.Status);
      Assert.Equal(17, stopped.Step);
      Assert.Equal(17, Checkpoint.Read(first.CheckpointPath).Header.Step);
      Assert.False(File.Exists(first.WeightsPath), "a cancelled run writes no final weights");

      var resumed = Run(_fixture.Run("split", options, resume: true));

      Assert.Equal(TrainStatus.Completed, resumed.Status);
      Assert.Equal(File.ReadAllBytes(_fixture.Path_("straight.bin")), File.ReadAllBytes(_fixture.Path_("split.bin")));
      var a = Checkpoint.Read(_fixture.Path_("straight.ckpt"));
      var b = Checkpoint.Read(_fixture.Path_("split.ckpt"));
      Assert.Equal(a.FirstMoment, b.FirstMoment);
      Assert.Equal(a.SecondMoment, b.SecondMoment);
   }

   [Fact]
   public void ResumingSeveralTimesStillEqualsAnUninterruptedRun()
   {
      var options = _fixture.Options(30);
      Run(_fixture.Run("one", options));

      // Time limit of about zero: each call does at most the work before the check, so use cancellation
      // after a few steps three times.
      for (var round = 0; round < 3; round++)
      {
         using var cancel = new CancellationTokenSource();
         var target = (round + 1) * 8;
         var result = Run(_fixture.Run("pieces", options, resume: round > 0, onStep: s => { if (s.Step + 1 == target) cancel.Cancel(); }), cancel.Token);
         Assert.Equal(TrainStatus.Cancelled, result.Status);
         Assert.Equal(target, result.Step);
      }

      Assert.Equal(TrainStatus.Completed, Run(_fixture.Run("pieces", options, resume: true)).Status);
      Assert.Equal(File.ReadAllBytes(_fixture.Path_("one.bin")), File.ReadAllBytes(_fixture.Path_("pieces.bin")));
   }

   [Fact]
   public void TheTimeLimitStopsWithACheckpointThatCanBeResumed()
   {
      var options = _fixture.Options(30);
      Run(_fixture.Run("whole", options));

      // A limit of 0.6 ms; every step sleeps 5 ms, so the limit is passed after the first step.
      var limited = _fixture.Run("limited", options with { MaxMinutes = 1e-5 }, onStep: _ => Thread.Sleep(5));
      var stopped = Run(limited);
      Assert.Equal(TrainStatus.TimeLimit, stopped.Status);
      Assert.InRange(stopped.Step, 1, 5);
      Assert.Equal(stopped.Step, Checkpoint.Read(limited.CheckpointPath).Header.Step);
      Assert.True(File.Exists(limited.CheckpointPath));

      Run(_fixture.Run("limited", options, resume: true));
      Assert.Equal(File.ReadAllBytes(_fixture.Path_("whole.bin")), File.ReadAllBytes(_fixture.Path_("limited.bin")));
   }

   [Fact]
   public void OneThreadAndSeveralThreadsGiveIdenticalWeights()
   {
      Run(_fixture.Run("t1", _fixture.Options(15), threads: 1));
      Run(_fixture.Run("t4", _fixture.Options(15), threads: 4));
      Run(_fixture.Run("t8", _fixture.Options(15), threads: 8));

      var one = File.ReadAllBytes(_fixture.Path_("t1.bin"));
      Assert.Equal(one, File.ReadAllBytes(_fixture.Path_("t4.bin")));
      Assert.Equal(one, File.ReadAllBytes(_fixture.Path_("t8.bin")));
   }

   [Fact]
   public void ANonFiniteLossStopsTheRunNamesTheStepAndWritesNoWeights()
   {
      // A good weights file already exists: it must not be replaced.
      var run = _fixture.Run("nan", _fixture.Options(30), lossFilter: (step, loss) => step == 7 ? double.NaN : loss);
      File.WriteAllText(run.WeightsPath, "previous weights");

      var result = Run(run);

      Assert.Equal(TrainStatus.Diverged, result.Status);
      Assert.Equal(7, result.Step);
      Assert.Contains("step 7", result.Message);
      Assert.Equal("previous weights", File.ReadAllText(run.WeightsPath));
      // The state before the bad step is saved, so a resume with a lower learning rate is possible.
      Assert.Equal(7, Checkpoint.Read(run.CheckpointPath).Header.Step);
   }

   [Fact]
   public void ADivergingRunDoesNotOverwriteALaterGoodCheckpointWithBadValues()
   {
      var run = _fixture.Run("bad", _fixture.Options(30), lossFilter: (step, loss) => step == 3 ? double.PositiveInfinity : loss);
      var result = Run(run);

      Assert.Equal(TrainStatus.Diverged, result.Status);
      var checkpoint = Checkpoint.Read(run.CheckpointPath);
      Assert.All(checkpoint.Weights, w => Assert.True(float.IsFinite(w)));
   }

   [Fact]
   public void ATooLargeLearningRateThatBlowsUpTheWeightsIsReported()
   {
      // Not asserted to diverge on every machine, so only the invariant is checked: whatever happens, a run
      // that reports Completed has finite weights, and one that diverges wrote no weights file.
      var run = _fixture.Run("hot", _fixture.Options(60) with { LearningRate = 1e6, ClipNorm = 0 });
      var result = Run(run);

      if (result.Status == TrainStatus.Diverged)
         Assert.False(File.Exists(run.WeightsPath));
      else
         Assert.All(StoriesWeights.Load(run.WeightsPath, _fixture.Tokenizer.Identity).Data, w => Assert.True(float.IsFinite(w)));
   }

   [Fact]
   public void ACheckpointForAnotherConfigTokenizerOrSeedIsRefusedWithAMessage()
   {
      var options = _fixture.Options(20);
      var made = _fixture.Run("m", options);
      Run(made);
      var data = Checkpoint.Read(made.CheckpointPath);

      // Another seed (or any math option).
      var seed = Assert.Throws<InvalidDataException>(() => Run(_fixture.Run("m", options with { Seed = 99 }, resume: true)));
      Assert.Contains("seed", seed.Message);
      var rate = Assert.Throws<InvalidDataException>(() => Run(_fixture.Run("m", options with { LearningRate = 0.5 }, resume: true)));
      Assert.Contains("learning rate", rate.Message);

      // Another config: the checkpoint header says one block, the command two.
      var config = Assert.Throws<InvalidDataException>(() =>
         Run(new TrainRun
         {
            Config = TrainingFixture.Config with { Blocks = 2 },
            TokenizerIdentity = _fixture.Tokenizer.Identity,
            Train = _fixture.Train,
            Valid = _fixture.Valid,
            Options = options,
            MatMul = new Llm.Stories.Core.Linear.ManagedMatMul(1),
            CheckpointPath = made.CheckpointPath,
            WeightsPath = _fixture.Path_("never.bin"),
            Resume = true,
         }));
      Assert.Contains("config", config.Message);

      // Another tokenizer identity recorded in the checkpoint.
      var other = new CheckpointHeader(data.Header.Step, data.Header.Seed, data.Header.Options, data.Header.Config, "some other tokenizer", 0, 0, 0, 0);
      var adam = new StoriesAdam(data.Weights.Length);
      var weights = new StoriesWeights(TrainingFixture.Config);
      Checkpoint.Write(_fixture.Path_("foreign.ckpt"), other, weights, adam);
      var tokenizer = Assert.Throws<InvalidDataException>(() => Run(_fixture.Run("foreign", options, resume: true)));
      Assert.Contains("tokenizer identity", tokenizer.Message);
      Assert.False(File.Exists(_fixture.Path_("foreign.bin")));
   }

   [Fact]
   public void ResumingWithoutACheckpointIsAnError()
   {
      Assert.Throws<FileNotFoundException>(() => Run(_fixture.Run("nothing", _fixture.Options(10), resume: true)));
   }

   [Fact]
   public void InvalidOptionsAreReportedTogether()
   {
      var error = Assert.Throws<ArgumentException>(() => Run(_fixture.Run("bad", _fixture.Options(10) with { Batch = 0, LearningRate = -1, EvalWindows = 0 })));
      Assert.Contains("batch", error.Message);
      Assert.Contains("learning rate", error.Message);
      Assert.Contains("eval windows", error.Message);
   }

   [Fact]
   public void ATokenizerThatDoesNotMatchTheTokenFilesIsRefused()
   {
      var run = new TrainRun
      {
         Config = TrainingFixture.Config,
         TokenizerIdentity = "not the identity of these token files",
         Train = _fixture.Train,
         Valid = _fixture.Valid,
         Options = _fixture.Options(5),
         MatMul = new Llm.Stories.Core.Linear.ManagedMatMul(1),
         CheckpointPath = _fixture.Path_("x.ckpt"),
         WeightsPath = _fixture.Path_("x.bin"),
      };

      Assert.Contains("different tokenizer", Assert.Throws<ArgumentException>(() => Run(run)).Message);
   }

   [Fact]
   public void ReportsAndTheCsvLogCarryTheNumbers()
   {
      var lines = new List<string>();
      var run = _fixture.Run("log", _fixture.Options(20), log: lines.Add, csv: true);
      Run(run);

      Assert.Contains(lines, l => l.StartsWith("start: validation loss", StringComparison.Ordinal) && l.Contains("uniform guess"));
      Assert.Contains(lines, l => l.StartsWith("step 5/20", StringComparison.Ordinal) && l.Contains("tok/s") && l.Contains("grad") && l.Contains("lr"));
      Assert.Contains(lines, l => l.StartsWith("step 10/20", StringComparison.Ordinal) && l.Contains("validation"));
      Assert.DoesNotContain(lines, l => l.StartsWith("step 5/20", StringComparison.Ordinal) && l.Contains("validation"));
      Assert.Contains(lines, l => l.StartsWith("done:", StringComparison.Ordinal));

      var csv = File.ReadAllLines(run.LogCsvPath!);
      Assert.StartsWith("step,learning_rate,train_loss", csv[0]);
      Assert.Equal(1 + 4, csv.Length);   // every 5 steps over 20
      Assert.EndsWith(",", csv[1]);      // no validation loss at step 5
      Assert.DoesNotContain(",,", csv[2]);   // step 10 has one
   }

   [Fact]
   public void EvaluationUsesTheSameWindowsEveryTimeSoTheNumberIsComparable()
   {
      var weights = StoriesWeights.CreateRandom(TrainingFixture.Config, 3);
      var mm = new Llm.Stories.Core.Linear.ManagedMatMul(1);
      var model = new StoriesTransformer(mm, 1);
      var act = new StoriesActivations(TrainingFixture.Config, 4, TrainingFixture.Config.Context);
      var starts = Llm.Stories.Trainer.Data.WindowSampler.ValidationStarts(_fixture.Valid.Length, TrainingFixture.Config.Context, 8);

      var a = StoriesTrainer.Evaluate(model, weights, act, _fixture.Valid, starts, TrainingFixture.Config.Context, 4);
      var b = StoriesTrainer.Evaluate(model, weights, act, _fixture.Valid, starts, TrainingFixture.Config.Context, 4);
      var oneAtATime = StoriesTrainer.Evaluate(model, weights, new StoriesActivations(TrainingFixture.Config, 1, TrainingFixture.Config.Context), _fixture.Valid, starts, TrainingFixture.Config.Context, 1);

      Assert.Equal(a, b);
      Assert.Equal(a, oneAtATime, 6);   // the batch size does not change the result
      Assert.InRange(a, Math.Log(257) - 0.5, Math.Log(257) + 0.5);
   }
}
