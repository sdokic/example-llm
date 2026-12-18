using System.Globalization;
using Llm.Stories.Core;
using Llm.Stories.Trainer.Benchmark;

namespace Llm.Stories.Trainer;

/// <summary>The command line of the stories trainer. Kept apart from <c>Program.cs</c> so tests
/// can run commands and read the output. Commands: <c>bench</c> (case 022), the data commands
/// <c>make-slices</c>, <c>train-tokenizer</c> and <c>encode</c> (case 023) the model commands <c>params</c>
/// and <c>init-weights</c> (case 024) and the commands <c>train</c>, <c>generate</c> and <c>copy-check</c> (case 025).</summary>
public static class Cli
{
   public static int Run(string[] args, TextWriter output, TextWriter error, CancellationToken cancellation = default)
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
         case "bench":
            return RunBench(args, output, error);
         case "make-slices":
            return DataCommands.MakeSlices(args, output, error);
         case "train-tokenizer":
            return DataCommands.TrainTokenizer(args, output, error);
         case "encode":
            return DataCommands.Encode(args, output, error);
         case "train":
            return TrainCommands.Train(args, output, error, cancellation);
         case "generate":
            return TrainCommands.Generate(args, output, error, cancellation);
         case "copy-check":
            return TrainCommands.CopyCheckCommand(args, output, error);
         case "params":
            return ModelCommands.Params(args, output, error);
         case "init-weights":
            return ModelCommands.InitWeights(args, output, error);
         default:
            error.WriteLine($"Unknown command '{args[0]}'.");
            WriteUsage(error);
            return 1;
      }
   }

   private static int RunBench(string[] args, TextWriter output, TextWriter error)
   {
      var o = new BenchOptions();
      for (var i = 1; i < args.Length; i++)
      {
         var name = args[i];
         switch (name)
         {
            case "--reference":
               o = o with { Reference = true };
               continue;
            case "--no-candidates":
               o = o with { Candidates = false };
               continue;
            case "--no-attention":
               o = o with { Attention = false };
               continue;
            case "--rows" or "--d-model" or "--vocab" or "--context" or "--threads" or "--repeats" or "--seed":
               if (i + 1 >= args.Length || !int.TryParse(args[i + 1], NumberStyles.None, CultureInfo.InvariantCulture, out var value))
               {
                  error.WriteLine($"{name} needs a whole number, 0 or more.");
                  return 1;
               }

               i++;
               o = name switch
               {
                  "--rows" => o with { Rows = value },
                  "--d-model" => o with { DModel = value },
                  "--vocab" => o with { Vocab = value },
                  "--context" => o with { Context = value },
                  "--threads" => o with { Threads = value },
                  "--repeats" => o with { Repeats = value },
                  _ => o with { Seed = value },
               };
               continue;
            default:
               error.WriteLine($"Unknown option '{name}' for bench.");
               WriteUsage(error);
               return 1;
         }
      }

      var problem = Validate(o);
      if (problem is not null)
      {
         error.WriteLine(problem);
         return 1;
      }

      return Bench.Run(o, output);
   }

   private static string? Validate(BenchOptions o)
   {
      if (o.Rows < 1 || o.DModel < 1 || o.Vocab < 1 || o.Context < 1)
         return "--rows, --d-model, --vocab and --context must be at least 1.";
      if (o.Repeats < 1)
         return "--repeats must be at least 1.";
      if (o.Rows % o.Context != 0)
         return $"--rows ({o.Rows}) must be a multiple of --context ({o.Context}).";
      if (o.Candidates && o.Rows % ConfigCandidates.All[0].Context != 0)
         return $"--rows must be a multiple of {ConfigCandidates.All[0].Context} for the candidate configs (or pass --no-candidates).";
      return null;
   }

   private static void WriteUsage(TextWriter writer)
   {
      writer.WriteLine($"{StoriesInfo.Name} trainer. Commands:");
      writer.WriteLine("  bench [--rows <n>] [--d-model <n>] [--vocab <n>] [--context <n>] [--threads <n>]");
      writer.WriteLine("        [--repeats <n>] [--seed <n>] [--reference] [--no-candidates] [--no-attention]");
      writer.WriteLine("      matrix-multiply GFLOPS and training-step tokens per second (defaults: 2048 rows, d_model 128,");
      writer.WriteLine("      vocabulary 4096, context 128, all cores, 5 repeats, seed 42). Run it in Release:");
      writer.WriteLine("      dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- bench");
      writer.WriteLine("      --reference also times the slow triple loop; --no-candidates sizes the step workload from the options");
      writer.WriteLine("      instead of the three candidate configs; --no-attention leaves the per-head attention products out of the step.");
      writer.WriteLine("  make-slices [--train-source <file>] [--valid-source <file>] [--out-dir <dir>] [--train-bytes <n>] [--valid-bytes <n>]");
      writer.WriteLine("      write the training and validation slices of whole stories (defaults: TinyStories-train.txt, TinyStories-valid.txt,");
      writer.WriteLine("      data/tinystories, 20000000 and 2000000 bytes); training stories that also occur in validation are removed");
      writer.WriteLine("  train-tokenizer [--input <slice>] [--vocab <n>] [--out <file>]");
      writer.WriteLine("      learn a byte-level BPE tokenizer from the training slice only (default vocabulary 4096, data/stories/tokenizer.json)");
      writer.WriteLine("  encode --input <slice> --out <file.tokens.bin> [--tokenizer <file>]");
      writer.WriteLine("      write a slice as 16-bit token ids (end token after every story) with a .json side file");
      writer.WriteLine("  params [--blocks <n>] [--d-model <n>] [--heads <n>] [--ff <n>] [--context <n>] [--vocab <n>] [--batch <n>] [--positions <n>]");
      writer.WriteLine("      per-tensor parameter counts and the total, computed from the config (default 4 blocks, d_model 128, 8 heads,");
      writer.WriteLine("      feed-forward 512, context 128, vocabulary 4096); --batch/--positions also print the memory for training");
      writer.WriteLine("  init-weights [config options] [--seed <n>] [--out <file>] [--tokenizer <file> | --tokenizer-identity <hash>]");
      writer.WriteLine("      write seeded random, untrained weights (default seed 42, data/stories/weights-init.bin)");
      writer.WriteLine("  train [--steps <n>] [--batch <n>] [--lr <x>] [--seed <n>] [--resume] [--managed] [--max-minutes <x>] [more: see below]");
      writer.WriteLine("      train on data/stories/train.tokens.bin and write data/stories/weights.bin; checkpoints go to data/stories/checkpoint.ckpt");
      writer.WriteLine("      every --checkpoint-minutes (default 5) and on Ctrl+C; run the same command with --resume to continue.");
      writer.WriteLine("      options: --tokenizer --train-tokens --valid-tokens --out --checkpoint --log-csv --blocks --d-model --heads --ff --context --vocab");
      writer.WriteLine("      --warmup-steps --min-lr-fraction --beta1 --beta2 --epsilon --clip --log-every --eval-every --eval-windows --checkpoint-minutes --threads");
      writer.WriteLine("      --managed uses the managed multiply (needed for bit-exact resume; the native one is faster)");
      writer.WriteLine("  generate --prompt <text> [--weights <file>] [--tokenizer <file>] [--seed <n>] [--temperature <x>] [--top-k <n>] [--max-tokens <n>]");
      writer.WriteLine("      continue a prompt with the trained model; the same seed gives the same text (top-k 0 means no limit)");
      writer.WriteLine("  copy-check (--text <string> | --text-file <file>) [--slice <file>] [--window <chars>]");
      writer.WriteLine("      search every window of the text in the training slice and report the longest copied passage");
   }
}
