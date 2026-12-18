using System.Buffers.Binary;
using System.Text.Json;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Trainer.Data;

/// <summary>What the side file next to a token file records.</summary>
public sealed record TokenFileInfo(string TokenizerIdentity, int VocabSize, int EndId, int Stories, long Tokens);

/// <summary>Token files: raw little-endian <see cref="ushort"/> ids, one per token, with the end
/// token after every story, and a small JSON side file with the tokenizer identity, vocabulary size,
/// story count and token count (<c>train.tokens.bin</c> and <c>train.tokens.json</c>).</summary>
public static class TokenFiles
{
   public const int MaxVocabSize = ushort.MaxValue;

   private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

   public static string SidePath(string tokenPath) =>
      Path.ChangeExtension(tokenPath, ".json");

   /// <summary>Encodes every story and appends the end token after it. Streams to disk: the ids of
   /// one story are in memory at a time.</summary>
   public static TokenFileInfo Write(string path, IStoryTokenizer tokenizer, IEnumerable<string> stories)
   {
      ArgumentNullException.ThrowIfNull(tokenizer);
      ArgumentNullException.ThrowIfNull(stories);
      if (tokenizer.VocabSize > MaxVocabSize)
         throw new ArgumentException($"A vocabulary of {tokenizer.VocabSize} ids does not fit in 16 bits (largest is {MaxVocabSize}).", nameof(tokenizer));

      var directory = Path.GetDirectoryName(Path.GetFullPath(path));
      if (!string.IsNullOrEmpty(directory))
         Directory.CreateDirectory(directory);

      var count = 0;
      long tokens = 0;
      using (var output = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
      {
         foreach (var story in stories)
         {
            var ids = tokenizer.Encode(story);
            var bytes = new byte[(ids.Length + 1) * 2];
            for (var i = 0; i < ids.Length; i++)
               BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2), (ushort)ids[i]);
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(ids.Length * 2), (ushort)tokenizer.EndId);

            output.Write(bytes);
            tokens += ids.Length + 1;
            count++;
         }
      }

      var info = new TokenFileInfo(tokenizer.Identity, tokenizer.VocabSize, tokenizer.EndId, count, tokens);
      File.WriteAllText(SidePath(path), JsonSerializer.Serialize(info, JsonOptions) + "\n");
      return info;
   }

   public static TokenFileInfo ReadInfo(string tokenPath)
   {
      var side = SidePath(tokenPath);
      if (!File.Exists(side))
         throw new FileNotFoundException($"Side file not found: {side}", side);

      try
      {
         return JsonSerializer.Deserialize<TokenFileInfo>(File.ReadAllText(side), JsonOptions)
            ?? throw new InvalidDataException($"{side} is empty.");
      }
      catch (JsonException e)
      {
         throw new InvalidDataException($"{side} is not a valid token file description ({e.Message}).", e);
      }
   }
}

/// <summary>A token file held in memory (about 10 MB for the training slice) that hands out windows
/// of ids. It refuses a file made with another tokenizer.</summary>
public sealed class TokenFileReader
{
   private readonly ushort[] _ids;

   private TokenFileReader(ushort[] ids, TokenFileInfo info)
   {
      _ids = ids;
      Info = info;
   }

   public TokenFileInfo Info { get; }

   public long Length => _ids.Length;

   public int StoryCount => Info.Stories;

   /// <exception cref="InvalidDataException">The tokenizer identity differs, the file does not match
   /// its side file, or an id is outside the vocabulary.</exception>
   public static TokenFileReader Open(string path, IStoryTokenizer tokenizer)
   {
      ArgumentNullException.ThrowIfNull(tokenizer);
      var info = TokenFiles.ReadInfo(path);

      if (!string.Equals(info.TokenizerIdentity, tokenizer.Identity, StringComparison.Ordinal))
         throw new InvalidDataException(
            $"{path} was made with tokenizer {info.TokenizerIdentity}, but the loaded tokenizer is {tokenizer.Identity}. Encode the data again with the loaded tokenizer.");

      var bytes = File.ReadAllBytes(path);
      if (bytes.Length % 2 != 0)
         throw new InvalidDataException($"{path} has an odd number of bytes ({bytes.Length}); it is not a file of 16-bit ids.");

      var ids = new ushort[bytes.Length / 2];
      var stories = 0;
      for (var i = 0; i < ids.Length; i++)
      {
         ids[i] = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * 2));
         if (ids[i] >= tokenizer.VocabSize)
            throw new InvalidDataException($"{path}: id {ids[i]} at position {i} is outside the vocabulary of {tokenizer.VocabSize}.");
         if (ids[i] == tokenizer.EndId)
            stories++;
      }

      if (ids.Length != info.Tokens || stories != info.Stories)
         throw new InvalidDataException(
            $"{path} holds {ids.Length} tokens and {stories} stories, but its side file says {info.Tokens} and {info.Stories}.");

      return new TokenFileReader(ids, info);
   }

   /// <summary>A window of <paramref name="length"/> ids starting at <paramref name="start"/>. It may
   /// run across story boundaries (the end token is in the data).</summary>
   public ReadOnlySpan<ushort> Window(long start, int length)
   {
      if (start < 0 || length < 0 || start + length > _ids.Length)
         throw new ArgumentOutOfRangeException(nameof(start), $"Window [{start}, {start + length}) is outside the {_ids.Length} tokens of the file.");
      return _ids.AsSpan((int)start, length);
   }
}
