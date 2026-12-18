using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace Llm.Stories.Core.Tokenization;

/// <summary>Byte-level BPE. Ids 0 to 255 are the raw bytes, id 256 is the end-of-story token and
/// learned merges take ids 257 and up in the order they were learned, so the vocabulary size is
/// <c>257 + merges</c>. Immutable once built; <see cref="Encode"/> may be called from several threads.</summary>
public sealed class BpeTokenizer : IStoryTokenizer
{
   public const int ByteCount = 256;
   public const int EndTokenId = 256;
   public const int FirstMergeId = 257;

   private readonly (int Left, int Right)[] _merges;
   private readonly Dictionary<long, int> _rank = [];
   private readonly byte[][] _tokenBytes;

   private readonly Dictionary<string, int[]> _cache = [];
   private readonly Dictionary<string, int[]>.AlternateLookup<ReadOnlySpan<char>> _cacheLookup;

   /// <param name="merges">Merge rules in the order they were learned. Merge <c>i</c> makes id
   /// <c>257 + i</c> from two earlier ids.</param>
   public BpeTokenizer(IReadOnlyList<(int Left, int Right)> merges)
   {
      ArgumentNullException.ThrowIfNull(merges);
      _merges = [.. merges];
      _tokenBytes = new byte[FirstMergeId + _merges.Length][];

      for (var b = 0; b < ByteCount; b++)
         _tokenBytes[b] = [(byte)b];
      _tokenBytes[EndTokenId] = Encoding.UTF8.GetBytes(PieceSplitter.EndMarker);

      for (var i = 0; i < _merges.Length; i++)
      {
         var (left, right) = _merges[i];
         var id = FirstMergeId + i;
         if (left < 0 || left >= id || left == EndTokenId || right < 0 || right >= id || right == EndTokenId)
            throw new ArgumentException($"Merge {i} ({left}, {right}) uses an id that does not exist yet or is the end token.", nameof(merges));
         if (!_rank.TryAdd(Key(left, right), i))
            throw new ArgumentException($"Merge {i} ({left}, {right}) repeats an earlier merge.", nameof(merges));

         _tokenBytes[id] = [.. _tokenBytes[left], .. _tokenBytes[right]];
      }

      _cacheLookup = _cache.GetAlternateLookup<ReadOnlySpan<char>>();
      Identity = ComputeIdentity(EndTokenId, _merges);
   }

   public int VocabSize => FirstMergeId + _merges.Length;

   public int EndId => EndTokenId;

   public string Identity { get; }

   public IReadOnlyList<(int Left, int Right)> Merges => _merges;

   public static string ComputeIdentity(int endId, IReadOnlyList<(int Left, int Right)> merges)
   {
      using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
      Span<byte> buffer = stackalloc byte[8];
      BinaryPrimitives.WriteInt32LittleEndian(buffer, endId);
      hash.AppendData(buffer[..4]);
      foreach (var (left, right) in merges)
      {
         BinaryPrimitives.WriteInt32LittleEndian(buffer, left);
         BinaryPrimitives.WriteInt32LittleEndian(buffer[4..], right);
         hash.AppendData(buffer);
      }

      return Convert.ToHexStringLower(hash.GetHashAndReset());
   }

   public int[] Encode(string text) => [.. EncodePieces(text).SelectMany(p => p)];

   /// <summary>The ids of each pre-split piece (see <see cref="PieceSplitter"/>), in order. The end marker
   /// is a piece of its own. Concatenated, the pieces are exactly <see cref="Encode"/>.</summary>
   public List<int[]> EncodePieces(string text)
   {
      ArgumentNullException.ThrowIfNull(text);
      var pieces = new List<int[]>();
      foreach (var (start, length) in PieceSplitter.SplitRanges(text))
      {
         var piece = text.AsSpan(start, length);
         pieces.Add(piece.SequenceEqual(PieceSplitter.EndMarker) ? [EndTokenId] : EncodePiece(piece));
      }

      return pieces;
   }

   public string Decode(IReadOnlyList<int> ids)
   {
      ArgumentNullException.ThrowIfNull(ids);
      var decoder = CreateDecoder();
      var text = new StringBuilder();
      foreach (var id in ids)
         text.Append(decoder.Append(id));
      text.Append(decoder.Finish());
      return text.ToString();
   }

   public StoryDecoder CreateDecoder() => new(this);

   public string TokenText(int id)
   {
      var bytes = BytesOf(id);
      if (id == EndTokenId)
         return PieceSplitter.EndMarker;

      var text = new StringBuilder();
      var rest = bytes.AsSpan();
      while (!rest.IsEmpty)
      {
         var status = Rune.DecodeFromUtf8(rest, out var rune, out var consumed);
         if (status == System.Buffers.OperationStatus.Done)
         {
            AppendVisible(text, rune);
            rest = rest[consumed..];
         }
         else
         {
            text.Append("\\x").Append(rest[0].ToString("X2", System.Globalization.CultureInfo.InvariantCulture));
            rest = rest[1..];
         }
      }

      return text.ToString();
   }

   /// <summary>The UTF-8 bytes a token stands for (a copy). The end token is the bytes of its marker text.</summary>
   public byte[] GetTokenBytes(int id) => (byte[])BytesOf(id).Clone();

   /// <summary>Number of bytes a token stands for.</summary>
   public int ByteLength(int id) => BytesOf(id).Length;

   internal byte[] BytesOf(int id)
   {
      if ((uint)id >= (uint)_tokenBytes.Length)
         throw new ArgumentOutOfRangeException(nameof(id), id, $"Token id must be 0 to {_tokenBytes.Length - 1}.");
      return _tokenBytes[id];
   }

   private static void AppendVisible(StringBuilder text, Rune rune)
   {
      switch (rune.Value)
      {
         case '\n': text.Append("\\n"); break;
         case '\r': text.Append("\\r"); break;
         case '\t': text.Append("\\t"); break;
         case '\\': text.Append("\\\\"); break;
         default:
            if (Rune.IsControl(rune))
               text.Append("\\u").Append(rune.Value.ToString("X4", System.Globalization.CultureInfo.InvariantCulture));
            else
               text.Append(rune.ToString());
            break;
      }
   }

   private int[] EncodePiece(ReadOnlySpan<char> piece)
   {
      lock (_cache)
      {
         if (_cacheLookup.TryGetValue(piece, out var cached))
            return cached;
      }

      var ids = EncodeBytes(Encoding.UTF8.GetBytes(piece.ToString()));
      lock (_cache)
      {
         _cache[piece.ToString()] = ids;
      }

      return ids;
   }

   /// <summary>Applies merges by rank, lowest first, until none applies.</summary>
   private int[] EncodeBytes(byte[] bytes)
   {
      var ids = new List<int>(bytes.Length);
      foreach (var b in bytes)
         ids.Add(b);

      while (ids.Count > 1)
      {
         var bestRank = int.MaxValue;
         for (var i = 0; i + 1 < ids.Count; i++)
            if (_rank.TryGetValue(Key(ids[i], ids[i + 1]), out var rank) && rank < bestRank)
               bestRank = rank;

         if (bestRank == int.MaxValue)
            break;

         var (left, right) = _merges[bestRank];
         var merged = FirstMergeId + bestRank;
         var write = 0;
         for (var read = 0; read < ids.Count; read++)
         {
            if (read + 1 < ids.Count && ids[read] == left && ids[read + 1] == right)
            {
               ids[write++] = merged;
               read++;
            }
            else
            {
               ids[write++] = ids[read];
            }
         }

         ids.RemoveRange(write, ids.Count - write);
      }

      return [.. ids];
   }

   internal static long Key(int left, int right) => ((long)left << 32) | (uint)right;
}

/// <summary>Turns ids back into text one at a time. The bytes of a UTF-8 character that is split
/// across tokens are held back until the character is complete.</summary>
public sealed class StoryDecoder
{
   private readonly BpeTokenizer _tokenizer;
   private readonly Decoder _decoder = Encoding.UTF8.GetDecoder();

   internal StoryDecoder(BpeTokenizer tokenizer)
   {
      _tokenizer = tokenizer;
   }

   /// <summary>Text that became complete with this token (possibly empty).</summary>
   public string Append(int id)
   {
      var bytes = _tokenizer.BytesOf(id);
      var chars = new char[_decoder.GetCharCount(bytes, 0, bytes.Length, flush: false)];
      var count = _decoder.GetChars(bytes, 0, bytes.Length, chars, 0, flush: false);
      return new string(chars, 0, count);
   }

   /// <summary>Ends the stream. An incomplete trailing sequence becomes the replacement character.</summary>
   public string Finish()
   {
      var chars = new char[4];
      var count = _decoder.GetChars([], 0, 0, chars, 0, flush: true);
      return new string(chars, 0, count);
   }
}
