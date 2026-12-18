using System.Globalization;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Trainer;

/// <summary>The model commands: <c>params</c> (per-tensor counts and the total, computed from the
/// config) and <c>init-weights</c> (seeded random weights in the binary weights file, for tests and
/// demos). Training commands arrive in case 025.</summary>
public static class ModelCommands
{
   private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

   private static readonly string[] ConfigOptions = ["--blocks", "--d-model", "--heads", "--ff", "--context", "--vocab"];

   public const string DefaultWeightsPath = "data/stories/weights-init.bin";

   public static int Params(string[] args, TextWriter output, TextWriter error)
   {
      if (!DataCommands.TryParse(args, [.. ConfigOptions, "--batch", "--positions"], error, out var o))
         return 1;
      if (!TryConfig(o, error, out var config))
         return 1;

      var spec = new StoriesSpec(config);
      output.WriteLine(string.Create(Inv,
         $"config: {config.Blocks} blocks, d_model {config.DModel}, {config.Heads} heads of {config.HeadSize}, feed-forward {config.FeedForward}, context {config.Context}, vocabulary {config.Vocab}"));
      output.WriteLine($"{"tensor",-22} {"shape",-14} {"parameters",10}");
      foreach (var tensor in spec.Tensors)
         output.WriteLine(string.Create(Inv, $"{tensor.Name,-22} {"[" + string.Join(", ", tensor.Shape) + "]",-14} {tensor.Count,10:N0}"));
      output.WriteLine(string.Create(Inv, $"{"total",-22} {"",-14} {spec.Total,10:N0}"));
      output.WriteLine("(the output layer reuses tok_emb, so it adds no parameters)");

      if (o.ContainsKey("--batch") || o.ContainsKey("--positions"))
      {
         if (!TryInt(o, "--batch", 16, error, out var batch) || !TryInt(o, "--positions", config.Context, error, out var positions))
            return 1;
         if (positions > config.Context)
         {
            error.WriteLine($"--positions ({positions}) cannot be more than the context ({config.Context}).");
            return 1;
         }

         var activations = StoriesActivations.EstimateBytes(config, batch, positions);
         var weights = 4L * spec.Total;
         output.WriteLine(string.Create(Inv, $"memory for {batch} windows of {positions} tokens:"));
         output.WriteLine(string.Create(Inv, $"  weights {Mib(weights):F1} MiB, gradients {Mib(weights):F1} MiB, Adam state {Mib(2 * weights):F1} MiB"));
         output.WriteLine(string.Create(Inv, $"  activations kept for the backward pass {Mib(activations):F1} MiB (backward work buffers not included)"));
      }

      return 0;
   }

   public static int InitWeights(string[] args, TextWriter output, TextWriter error)
   {
      if (!DataCommands.TryParse(args, [.. ConfigOptions, "--seed", "--out", "--tokenizer", "--tokenizer-identity"], error, out var o))
         return 1;
      if (!TryConfig(o, error, out var config))
         return 1;
      if (!TryLong(o, "--seed", 42, error, out var seed))
         return 1;

      string identity;
      if (o.TryGetValue("--tokenizer-identity", out var given))
      {
         identity = given;
         if (identity.Length == 0)
         {
            error.WriteLine("--tokenizer-identity must not be empty.");
            return 1;
         }
      }
      else
      {
         var tokenizerPath = o.GetValueOrDefault("--tokenizer", DataCommands.DefaultTokenizerPath);
         if (!File.Exists(tokenizerPath))
         {
            error.WriteLine($"Tokenizer file not found: {tokenizerPath}. Give --tokenizer <file> or --tokenizer-identity <hash>.");
            return 1;
         }

         try
         {
            var tokenizer = TokenizerFile.Load(tokenizerPath);
            identity = tokenizer.Identity;
            if (tokenizer.VocabSize != config.Vocab && !o.ContainsKey("--vocab"))
               config = config with { Vocab = tokenizer.VocabSize };
            else if (tokenizer.VocabSize != config.Vocab)
            {
               error.WriteLine($"The tokenizer has {tokenizer.VocabSize} ids but --vocab is {config.Vocab}.");
               return 1;
            }
         }
         catch (InvalidDataException e)
         {
            error.WriteLine($"init-weights failed: {e.Message}");
            return 1;
         }
      }

      var outPath = o.GetValueOrDefault("--out", DefaultWeightsPath);
      try
      {
         var weights = StoriesWeights.CreateRandom(config, seed);
         weights.Save(outPath, identity);
         output.WriteLine($"weights written to {outPath}");
         output.WriteLine(string.Create(Inv, $"{weights.Spec.Total:N0} parameters, {new FileInfo(outPath).Length:N0} bytes, seed {seed}"));
         output.WriteLine($"tokenizer identity: {identity}");
         output.WriteLine("these are random, untrained weights");
         return 0;
      }
      catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
      {
         error.WriteLine($"init-weights failed: {e.Message}");
         return 1;
      }
   }

   private static bool TryConfig(Dictionary<string, string> o, TextWriter error, out StoriesConfig config)
   {
      var d = StoriesConfig.Default;
      config = d;
      if (!TryInt(o, "--blocks", d.Blocks, error, out var blocks)
         || !TryInt(o, "--d-model", d.DModel, error, out var dModel)
         || !TryInt(o, "--heads", d.Heads, error, out var heads)
         || !TryInt(o, "--ff", d.FeedForward, error, out var ff)
         || !TryInt(o, "--context", d.Context, error, out var context)
         || !TryInt(o, "--vocab", d.Vocab, error, out var vocab))
         return false;

      config = new StoriesConfig(blocks, dModel, heads, ff, context, vocab);
      var problems = config.Problems();
      if (problems.Count > 0)
      {
         foreach (var problem in problems)
            error.WriteLine(problem);
         return false;
      }

      return true;
   }

   private static bool TryInt(Dictionary<string, string> o, string name, int fallback, TextWriter error, out int value)
   {
      value = fallback;
      if (o.TryGetValue(name, out var text) && !int.TryParse(text, NumberStyles.None, Inv, out value))
      {
         error.WriteLine($"{name} must be a whole number, 0 or more.");
         return false;
      }

      return true;
   }

   private static bool TryLong(Dictionary<string, string> o, string name, long fallback, TextWriter error, out long value)
   {
      value = fallback;
      if (o.TryGetValue(name, out var text) && !long.TryParse(text, NumberStyles.None, Inv, out value))
      {
         error.WriteLine($"{name} must be a whole number, 0 or more.");
         return false;
      }

      return true;
   }

   private static double Mib(long bytes) => bytes / 1024.0 / 1024.0;
}
