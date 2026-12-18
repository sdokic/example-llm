using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Llm.Stories.Core.Tokenization;

/// <summary>The tokenizer file: a format version, the vocabulary size, the end id, the identity
/// and the merges in order. The identity covers only the end id and the merges (see
/// <see cref="BpeTokenizer.ComputeIdentity"/>), so JSON formatting never changes it. It is
/// recomputed on load and compared with the stored value, which refuses a hand-edited file.</summary>
public static class TokenizerFile
{
   public const int FormatVersion = 1;

   public static string ToJson(BpeTokenizer tokenizer)
   {
      ArgumentNullException.ThrowIfNull(tokenizer);
      var text = new StringBuilder();
      text.Append("{\n");
      text.Append(CultureInfo.InvariantCulture, $"  \"format\": {FormatVersion},\n");
      text.Append(CultureInfo.InvariantCulture, $"  \"vocabSize\": {tokenizer.VocabSize},\n");
      text.Append(CultureInfo.InvariantCulture, $"  \"endId\": {tokenizer.EndId},\n");
      text.Append(CultureInfo.InvariantCulture, $"  \"identity\": \"{tokenizer.Identity}\",\n");
      text.Append("  \"merges\": [");

      var merges = tokenizer.Merges;
      for (var i = 0; i < merges.Count; i++)
      {
         text.Append(i == 0 ? "\n" : ",\n");
         text.Append(CultureInfo.InvariantCulture, $"    [{merges[i].Left}, {merges[i].Right}]");
      }

      text.Append(merges.Count == 0 ? "]\n}\n" : "\n  ]\n}\n");
      return text.ToString();
   }

   public static void Save(BpeTokenizer tokenizer, string path)
   {
      var directory = Path.GetDirectoryName(Path.GetFullPath(path));
      if (!string.IsNullOrEmpty(directory))
         Directory.CreateDirectory(directory);
      File.WriteAllText(path, ToJson(tokenizer), new UTF8Encoding(false));
   }

   /// <exception cref="InvalidDataException">The file is malformed, has another format version or
   /// its identity does not match its merges.</exception>
   public static BpeTokenizer Load(string path) => FromJson(File.ReadAllText(path), path);

   public static BpeTokenizer FromJson(string json, string source = "tokenizer")
   {
      try
      {
         using var document = JsonDocument.Parse(json);
         var root = document.RootElement;

         var format = root.GetProperty("format").GetInt32();
         if (format != FormatVersion)
            throw new InvalidDataException($"{source}: format {format} is not supported (expected {FormatVersion}).");

         var endId = root.GetProperty("endId").GetInt32();
         if (endId != BpeTokenizer.EndTokenId)
            throw new InvalidDataException($"{source}: end id {endId} is not {BpeTokenizer.EndTokenId}.");

         var merges = new List<(int, int)>();
         foreach (var pair in root.GetProperty("merges").EnumerateArray())
         {
            if (pair.GetArrayLength() != 2)
               throw new InvalidDataException($"{source}: a merge must have two ids.");
            merges.Add((pair[0].GetInt32(), pair[1].GetInt32()));
         }

         var vocabSize = root.GetProperty("vocabSize").GetInt32();
         if (vocabSize != BpeTokenizer.FirstMergeId + merges.Count)
            throw new InvalidDataException($"{source}: vocabulary size {vocabSize} does not match {merges.Count} merges.");

         var tokenizer = new BpeTokenizer(merges);
         var stored = root.GetProperty("identity").GetString();
         if (!string.Equals(stored, tokenizer.Identity, StringComparison.Ordinal))
            throw new InvalidDataException($"{source}: identity {stored} does not match the merges (computed {tokenizer.Identity}). The file was edited or damaged.");

         return tokenizer;
      }
      catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException or ArgumentException)
      {
         throw new InvalidDataException($"{source}: not a valid tokenizer file ({e.Message}).", e);
      }
   }
}
