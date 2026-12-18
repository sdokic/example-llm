using System.Globalization;
using Llm.Stories.Api.Contracts;

namespace Llm.Stories.Api.Model;

/// <summary>Where the files of a training run and of the data slices are (case 030). Each path can be set in
/// configuration (<c>Stories:TrainLogPath</c>, <c>CheckpointPath</c>, <c>TrainTokensInfoPath</c>,
/// <c>ValidTokensInfoPath</c>, <c>SlicePath</c>); otherwise it is found in a parent folder of the app, as the
/// model files are. The files are read on each request (except the slice, see <see cref="SliceCache"/>), so a
/// newer run shows up without a restart.</summary>
public sealed class StoriesFiles
{
   private const string TrainerCommand = "dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- ";

   public StoriesFiles(IConfiguration configuration, string contentRoot)
   {
      TrainLogPath = Find(configuration["Stories:TrainLogPath"], contentRoot, "data/stories/train-log.csv");
      CheckpointPath = Find(configuration["Stories:CheckpointPath"], contentRoot, "data/stories/checkpoint.ckpt");
      TrainTokensInfoPath = Find(configuration["Stories:TrainTokensInfoPath"], contentRoot, "data/stories/train.tokens.json");
      ValidTokensInfoPath = Find(configuration["Stories:ValidTokensInfoPath"], contentRoot, "data/stories/valid.tokens.json");
      SlicePath = Find(configuration["Stories:SlicePath"], contentRoot, "data/tinystories/train-20mb.txt");
   }

   public string TrainLogPath { get; }

   public string CheckpointPath { get; }

   public string TrainTokensInfoPath { get; }

   public string ValidTokensInfoPath { get; }

   public string SlicePath { get; }

   /// <summary>The commands that produce the training run files.</summary>
   public static IReadOnlyList<string> TrainFix { get; } =
   [
      TrainerCommand + "encode --input data/tinystories/train-20mb.txt --out data/stories/train.tokens.bin",
      TrainerCommand + "encode --input data/tinystories/valid-2mb.txt --out data/stories/valid.tokens.bin",
      TrainerCommand + "train --steps 12000 --lr 0.002 --seed 42 --managed",
   ];

   public static IReadOnlyList<string> SliceFix { get; } = [TrainerCommand + "make-slices"];

   private static string Find(string? configured, string contentRoot, string relative)
   {
      if (!string.IsNullOrWhiteSpace(configured))
         return Path.GetFullPath(configured, contentRoot);

      for (var dir = new DirectoryInfo(contentRoot); dir is not null; dir = dir.Parent)
      {
         var candidate = Path.Combine(dir.FullName, relative);
         if (File.Exists(candidate))
            return candidate;
      }

      return Path.Combine(contentRoot, relative);
   }
}

/// <summary>Reads <c>train-log.csv</c>: a header row of column names, then one row per report. Columns are found by
/// name, numbers use the invariant culture, an empty <c>validation_loss</c> means it was not measured at that
/// step. A row that cannot be read is skipped and counted.</summary>
public static class TrainLogReader
{
   public const int MaxRows = 5000;

   public sealed record Result(IReadOnlyList<TrainingRowDto> Rows, int Skipped, bool Truncated);

   private static readonly string[] Required = ["step", "learning_rate", "train_loss", "grad_norm", "tokens_per_second", "elapsed_seconds"];

   /// <exception cref="InvalidDataException">The header does not have the expected columns.</exception>
   public static Result Read(string path, int maxRows = MaxRows)
   {
      using var reader = new StreamReader(path);
      var header = reader.ReadLine()?.Split(',').Select(c => c.Trim()).ToArray() ?? [];
      var index = header.Select((name, i) => (name, i)).ToDictionary(x => x.name, x => x.i);
      var missing = Required.Where(c => !index.ContainsKey(c)).ToArray();
      if (missing.Length > 0)
         throw new InvalidDataException($"{Path.GetFileName(path)} lacks the column{(missing.Length == 1 ? string.Empty : "s")} {string.Join(", ", missing)}.");
      index.TryGetValue("validation_loss", out var validationColumn);
      var hasValidation = index.ContainsKey("validation_loss");

      var rows = new List<TrainingRowDto>();
      var skipped = 0;
      var truncated = false;
      string? line;
      while ((line = reader.ReadLine()) is not null)
      {
         if (string.IsNullOrWhiteSpace(line))
            continue;

         var parts = line.Split(',');
         if (!TryRow(parts, index, hasValidation ? validationColumn : -1, out var row))
         {
            skipped++;
            continue;
         }

         if (rows.Count >= maxRows)
         {
            truncated = true;
            break;
         }

         rows.Add(row);
      }

      return new Result(rows, skipped, truncated);
   }

   private static bool TryRow(string[] parts, Dictionary<string, int> index, int validationColumn, out TrainingRowDto row)
   {
      row = null!;
      if (parts.Length <= Required.Max(c => index[c]))
         return false;

      bool Get(string name, out double value) => double.TryParse(parts[index[name]], NumberStyles.Float, CultureInfo.InvariantCulture, out value) && double.IsFinite(value);

      if (!Get("step", out var step) || step != Math.Floor(step) || step < 0 ||
          !Get("learning_rate", out var lr) || !Get("train_loss", out var train) || !Get("grad_norm", out var grad) ||
          !Get("tokens_per_second", out var tps) || !Get("elapsed_seconds", out var elapsed))
         return false;

      double? validation = null;
      if (validationColumn >= 0 && validationColumn < parts.Length && parts[validationColumn].Trim().Length > 0)
      {
         if (!double.TryParse(parts[validationColumn], NumberStyles.Float, CultureInfo.InvariantCulture, out var v) || !double.IsFinite(v))
            return false;
         validation = v;
      }

      row = new TrainingRowDto((int)step, lr, train, grad, tps, elapsed, validation);
      return true;
   }
}

/// <summary>The training slice as one string, read on first use and kept (about 40 MB for the 20 MB slice).</summary>
public sealed class SliceCache
{
   private readonly object _gate = new();
   private string? _path;
   private string? _text;

   /// <summary>How many times a file was actually read (tests check that a second request reuses the text).</summary>
   public int LoadCount { get; private set; }

   /// <summary>The text of the slice, or null when the file does not exist.</summary>
   public string? Get(string path)
   {
      lock (_gate)
      {
         if (_text is not null && _path == path)
            return _text;
         if (!File.Exists(path))
            return null;

         _text = File.ReadAllText(path);
         _path = path;
         LoadCount++;
         return _text;
      }
   }
}
