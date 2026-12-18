namespace Llm.Stories.Core.Tokenization;

/// <summary>Learns byte-level BPE merges. Counts the distinct pieces and their frequencies once,
/// then merges on that table instead of on the text, with an index from each pair to the pieces
/// that contain it so a merge only touches the pieces it changes. Deterministic: no random numbers,
/// and ties between equally frequent pairs go to the numerically smallest <c>(left, right)</c>.</summary>
public static class BpeTrainer
{
   private sealed class Word(int[] ids, long frequency)
   {
      public int[] Ids = ids;
      public int Length = ids.Length;
      public long Frequency = frequency;
   }

   /// <summary>Trains until the vocabulary has <paramref name="vocabSize"/> ids (256 bytes, the end
   /// token and the merges) or no pair occurs more than once. The result can be smaller than asked
   /// when the text is small.</summary>
   public static BpeTokenizer Train(IEnumerable<string> stories, int vocabSize)
   {
      ArgumentNullException.ThrowIfNull(stories);
      if (vocabSize < BpeTokenizer.FirstMergeId)
         throw new ArgumentOutOfRangeException(nameof(vocabSize), vocabSize, $"Vocabulary size must be at least {BpeTokenizer.FirstMergeId} (bytes and the end token).");

      var words = CountPieces(stories);
      var pairCounts = new Dictionary<long, long>();
      var pairWords = new Dictionary<long, HashSet<int>>();

      for (var w = 0; w < words.Count; w++)
         AddPairs(words[w], w, pairCounts, pairWords);

      var merges = new List<(int Left, int Right)>();
      var target = vocabSize - BpeTokenizer.FirstMergeId;

      while (merges.Count < target)
      {
         var best = BestPair(pairCounts, out var bestCount);
         if (bestCount < 2)
            break;

         var left = (int)(best >> 32);
         var right = (int)(best & 0xFFFFFFFF);
         var newId = BpeTokenizer.FirstMergeId + merges.Count;
         merges.Add((left, right));

         foreach (var w in pairWords[best].ToArray())
         {
            var word = words[w];
            if (!Contains(word, left, right))
               continue;

            RemovePairs(word, pairCounts);
            Merge(word, left, right, newId);
            AddPairs(word, w, pairCounts, pairWords);
         }

         pairCounts.Remove(best);
         pairWords.Remove(best);
      }

      return new BpeTokenizer(merges);
   }

   private static List<Word> CountPieces(IEnumerable<string> stories)
   {
      var counts = new Dictionary<string, long>(StringComparer.Ordinal);
      foreach (var story in stories)
      {
         foreach (var (start, length) in PieceSplitter.SplitRanges(story))
         {
            var piece = story.Substring(start, length);
            if (piece == PieceSplitter.EndMarker)
               continue;

            counts[piece] = counts.GetValueOrDefault(piece) + 1;
         }
      }

      // Sorted so that nothing downstream depends on dictionary order.
      var pieces = counts.Keys.ToList();
      pieces.Sort(StringComparer.Ordinal);

      var words = new List<Word>(pieces.Count);
      foreach (var piece in pieces)
      {
         var bytes = System.Text.Encoding.UTF8.GetBytes(piece);
         var ids = new int[bytes.Length];
         for (var i = 0; i < bytes.Length; i++)
            ids[i] = bytes[i];
         words.Add(new Word(ids, counts[piece]));
      }

      return words;
   }

   private static long BestPair(Dictionary<long, long> pairCounts, out long bestCount)
   {
      var best = -1L;
      bestCount = 0;
      foreach (var (pair, count) in pairCounts)
      {
         if (count > bestCount || (count == bestCount && pair < best))
         {
            best = pair;
            bestCount = count;
         }
      }

      return best;
   }

   private static void AddPairs(Word word, int index, Dictionary<long, long> counts, Dictionary<long, HashSet<int>> index2)
   {
      for (var i = 0; i + 1 < word.Length; i++)
      {
         var key = BpeTokenizer.Key(word.Ids[i], word.Ids[i + 1]);
         counts[key] = counts.GetValueOrDefault(key) + word.Frequency;
         if (!index2.TryGetValue(key, out var set))
            index2[key] = set = [];
         set.Add(index);
      }
   }

   private static void RemovePairs(Word word, Dictionary<long, long> counts)
   {
      for (var i = 0; i + 1 < word.Length; i++)
      {
         var key = BpeTokenizer.Key(word.Ids[i], word.Ids[i + 1]);
         var left = counts[key] - word.Frequency;
         if (left <= 0)
            counts.Remove(key);
         else
            counts[key] = left;
      }
   }

   private static bool Contains(Word word, int left, int right)
   {
      for (var i = 0; i + 1 < word.Length; i++)
         if (word.Ids[i] == left && word.Ids[i + 1] == right)
            return true;
      return false;
   }

   /// <summary>Replaces every non-overlapping occurrence of the pair, left to right (the same rule
   /// the tokenizer uses when it encodes).</summary>
   private static void Merge(Word word, int left, int right, int newId)
   {
      var write = 0;
      for (var read = 0; read < word.Length; read++)
      {
         if (read + 1 < word.Length && word.Ids[read] == left && word.Ids[read + 1] == right)
         {
            word.Ids[write++] = newId;
            read++;
         }
         else
         {
            word.Ids[write++] = word.Ids[read];
         }
      }

      word.Length = write;
   }
}
