using System.Globalization;
using Llm.Core;
using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;
using Llm.Trainer.Corpus;
using Llm.Trainer.Training;
using Serilog;

namespace Llm.Trainer;

/// <summary>The command line of the trainer. Kept apart from <c>Program.cs</c> so tests can run
/// commands and read the output.</summary>
public static class Cli
{
   private const double ValidationFraction = 0.1;
   private const string SamplePrompt = "the ";
   private const int SampleLength = 40;
   private const float SampleTemperature = 0.7f;
   private const int SampleTopK = 5;
   private const int CheckLength = 600;

   private static readonly string[] SeedAndOut = ["--seed", "--out"];

   private static readonly string[] TrainOptionNames = ["--seed", "--steps", "--lr", "--batch", "--clip", "--corpus", "--out", "--log-every", "--any-start"];

   public static int Run(string[] args, TextWriter output, TextWriter error)
   {
      ArgumentNullException.ThrowIfNull(args);
      ArgumentNullException.ThrowIfNull(output);
      ArgumentNullException.ThrowIfNull(error);

      if (args.Length == 0)
      {
         WriteUsage(output);
         return 0;
      }

      switch (args[0])
      {
         case "init-weights":
            return InitWeights(args, output, error);
         case "make-corpus":
            return MakeCorpus(args, output, error);
         case "train":
            return Train(args, output, error);
         default:
            Log.Error("Unknown command {Command}", args[0]);
            error.WriteLine($"Unknown command '{args[0]}'.");
            WriteUsage(error);
            return 1;
      }
   }

   private static void WriteUsage(TextWriter writer)
   {
      writer.WriteLine($"{ModelInfo.Name} trainer. Commands:");
      writer.WriteLine("  init-weights [--seed <n>] [--out <path>]");
      writer.WriteLine("      write seeded random, untrained weights (default seed 42, data/weights.json)");
      writer.WriteLine("  make-corpus [--seed <n>] [--out <path>]");
      writer.WriteLine("      write the toy-grammar corpus, one sentence per line (default seed 42, data/corpus.txt)");
      writer.WriteLine("  train [--seed <n>] [--steps <n>] [--lr <x>] [--batch <n>] [--clip <x>] [--corpus <path>] [--out <path>] [--log-every <n>] [--any-start <0..1>]");
      writer.WriteLine("      train from seeded random weights and write them (defaults: seed 42, 6000 steps, lr 0.01, batch 16,");
      writer.WriteLine("      clip 1, any-start 0.8, corpus data/corpus.txt, out data/weights.json, log every 100 steps)");
   }

   private static int InitWeights(string[] args, TextWriter output, TextWriter error)
   {
      if (!TryParse(args, SeedAndOut, error, out var values))
      {
         return 1;
      }

      if (!TryGetLong(values, "--seed", 42, error, out var seed))
      {
         return 1;
      }

      var path = values.GetValueOrDefault("--out", Path.Combine("data", "weights.json"));
      var weights = ModelWeights.CreateRandom(ModelConfig.Default, seed);
      WriteFile(path, weights.ToJson());
      output.WriteLine($"Wrote {weights.Spec.TotalCount} untrained parameters (seed {seed}) to {path}.");
      return 0;
   }

   private static int MakeCorpus(string[] args, TextWriter output, TextWriter error)
   {
      if (!TryParse(args, SeedAndOut, error, out var values))
         return 1;

      if (!TryGetLong(values, "--seed", 42, error, out var seed))
         return 1;

      var path = values.GetValueOrDefault("--out", Path.Combine("data", "corpus.txt"));
      var sentences = ToyGrammar.Generate(seed);
      WriteFile(path, string.Join('\n', sentences) + "\n");

      Log.Information($"Wrote {sentences.Count} sentences (seed {seed}) to {path}.");
      return 0;
   }

   private static int Train(string[] args, TextWriter output, TextWriter error)
   {
      if (!TryParse(args, TrainOptionNames, error, out var values))
         return 1;

      var defaults = TrainOptions.Default;
      if (!TryGetLong(values, "--seed", defaults.Seed, error, out var seed)
          || !TryGetInt(values, "--steps", defaults.Steps, error, out var steps)
          || !TryGetFloat(values, "--lr", defaults.LearningRate, error, out var learningRate)
          || !TryGetInt(values, "--batch", defaults.BatchSize, error, out var batch)
          || !TryGetFloat(values, "--clip", defaults.ClipNorm, error, out var clip)
          || !TryGetInt(values, "--log-every", defaults.LogEvery, error, out var logEvery)
          || !TryGetFloat(values, "--any-start", (float)defaults.AnyStartFraction, error, out var anyStart))
      {
         return 1;
      }

      if (steps < 1 || batch < 1 || logEvery < 1)
      {
         Log.Error("--steps, --batch and --log-every must be at least 1");
         error.WriteLine("--steps, --batch and --log-every must be at least 1.");
         return 1;
      }

      if (anyStart is < 0 or > 1)
      {
         Log.Error("--any-start must be between 0 and 1, got {AnyStart}", anyStart);
         error.WriteLine("--any-start must be between 0 and 1.");
         return 1;
      }

      if (learningRate <= 0 || clip <= 0)
      {
         Log.Error("--lr and --clip must be greater than 0");
         error.WriteLine("--lr and --clip must be greater than 0.");
         return 1;
      }

      var corpusPath = values.GetValueOrDefault("--corpus", Path.Combine("data", "corpus.txt"));
      var outPath = values.GetValueOrDefault("--out", Path.Combine("data", "weights.json"));
      var config = ModelConfig.Default;
      var tokenizer = new CharTokenizer();

      CorpusData training;
      CorpusData validation;
      try
      {
         (training, validation) = CorpusData.Load(corpusPath, tokenizer).Split(ValidationFraction, tokenizer);
         training.Windows(config.ContextLength + 1);
         validation.Windows(config.ContextLength + 1);
      }
      catch (Exception e) when (e is IOException or InvalidDataException)
      {
         Log.Error(e, "Could not load the corpus from {Path}", corpusPath);
         error.WriteLine(e.Message);
         return 1;
      }

      Log.Information(
          "Training {Parameters} parameters on {Training} training and {Validation} validation sentences for {Steps} steps",
          ParameterSpec.For(config).TotalCount, training.Sentences.Count, validation.Sentences.Count, steps);
      var options = new TrainOptions(seed, steps, learningRate, batch, clip, logEvery, anyStart);
      output.WriteLine(
          $"Training {ParameterSpec.For(config).TotalCount} parameters: {training.Sentences.Count} training and {validation.Sentences.Count} validation sentences, " +
          $"{steps} steps, batch {batch}, lr {Format(learningRate)}, clip {Format(clip)}, any-start {Format(anyStart)}, seed {seed}.");
      output.WriteLine($"A uniform guess has loss {Format(TrainingLoop.UniformLoss(config))}.");

      TrainResult result;
      try
      {
         result = TrainingLoop.Train(config, training, validation, options, p =>
         {
            Console.WriteLine("\nCli: ***********************************************************");
            Log.Debug("Step {Step}: training loss {TrainingLoss}, validation loss {ValidationLoss}", p.Step, p.TrainingLoss, p.ValidationLoss);
            output.WriteLine($"step {p.Step,6}  training loss {Format(p.TrainingLoss)}  validation loss {Format(p.ValidationLoss)}");
         });
      }
      catch (TrainingDivergedException e)
      {
         Log.Error(e, "Training diverged, no weights were written");
         error.WriteLine($"{e.Message} No weights were written.");
         return 1;
      }

      WriteFile(outPath, result.Weights.ToJson());
      output.WriteLine(
          $"Wrote {result.Weights.Spec.TotalCount} parameters to {outPath}. " +
          $"Final training loss {Format(result.TrainingLoss)}, validation loss {Format(result.ValidationLoss)}.");

      var model = new Transformer(result.Weights);
      var text = string.Concat(
          Sampler.Generate(model, tokenizer, SamplePrompt, SampleLength, SampleTemperature, SampleTopK, seed).Select(s => s.Text));
      output.WriteLine($"Sample (prompt \"{SamplePrompt}\", temperature {Format(SampleTemperature)}, top-k {SampleTopK}, seed {seed}): {SamplePrompt}{text}");

      // The prompt ends in a space, so the first sentence is incomplete (it is the prompt plus the sample): count after it.
      var checkText = string.Concat(
          Sampler.Generate(model, tokenizer, SamplePrompt, CheckLength, SampleTemperature, SampleTopK, seed).Select(s => s.Text));
      var firstPeriod = checkText.IndexOf('.');
      var (valid, total) = ToyGrammar.CountSentences(checkText[(firstPeriod + 1)..]);
      Log.Information("Grammar check: {Valid} of {Total} sentences valid", valid, total);
      output.WriteLine($"Grammar check: {valid} of {total} sentences generated after the first one are sentences of the grammar ({CheckLength} characters, same sampling).");
      return 0;
   }

   private static string Format(float value) => value.ToString("0.####", CultureInfo.InvariantCulture);

   private static void WriteFile(string path, string content)
   {
      var directory = Path.GetDirectoryName(Path.GetFullPath(path));
      if (directory is not null)
      {
         Log.Information("Directory {Characters} has been created.", path);
         Directory.CreateDirectory(directory);
      }

      File.WriteAllText(path, content);
      Log.Information("Wrote {Characters} characters to {Path}", content.Length, path);
   }

   /// <summary>Reads <c>--name value</c> pairs after the command name. Anything else is an error.</summary>
   private static bool TryParse(string[] args, string[] allowed, TextWriter error, out Dictionary<string, string> values)
   {
      values = [];
      for (var i = 1; i < args.Length; i++)
      {
         if (!allowed.Contains(args[i]) || i + 1 >= args.Length)
         {
            Log.Error("Unknown or incomplete argument {Argument}", args[i]);
            error.WriteLine($"Unknown or incomplete argument '{args[i]}'.");
            return false;
         }

         values[args[i]] = args[++i];
      }

      return true;
   }

   private static bool TryGetLong(Dictionary<string, string> values, string name, long fallback, TextWriter error, out long result)
   {
      result = fallback;
      if (!values.TryGetValue(name, out var text))
         return true;

      if (long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out result))
         return true;

      Log.Error("The value {Value} for {Name} is not a whole number", text, name);
      error.WriteLine($"The value '{text}' for {name} is not a whole number.");
      return false;
   }

   private static bool TryGetInt(Dictionary<string, string> values, string name, int fallback, TextWriter error, out int result)
   {
      result = fallback;
      if (!values.TryGetValue(name, out var text))
         return true;

      if (int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out result))
         return true;

      Log.Error("The value {Value} for {Name} is not a whole number", text, name);
      error.WriteLine($"The value '{text}' for {name} is not a whole number.");
      return false;
   }

   private static bool TryGetFloat(Dictionary<string, string> values, string name, float fallback, TextWriter error, out float result)
   {
      result = fallback;
      if (!values.TryGetValue(name, out var text))
      {
         return true;
      }

      if (float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out result) && float.IsFinite(result))
      {
         return true;
      }

      Log.Error("The value {Value} for {Name} is not a finite number", text, name);
      error.WriteLine($"The value '{text}' for {name} is not a finite number.");
      return false;
   }
}
