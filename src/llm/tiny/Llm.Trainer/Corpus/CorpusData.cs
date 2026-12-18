using Llm.Core.Sampling;
using Llm.Core.Tokenization;

namespace Llm.Trainer.Corpus;

/// <summary>
/// A corpus as one token stream: the sentences joined by single spaces. It remembers where each sentence starts, because
/// a training window always begins at a sentence start (the prompt in the UI begins at position 0 too).
/// </summary>
public sealed class CorpusData
{
   private CorpusData(IReadOnlyList<string> sentences, int[] tokens, int[] sentenceStarts)
   {
      Sentences = sentences;
      Tokens = tokens;
      SentenceStarts = sentenceStarts;
   }

   public IReadOnlyList<string> Sentences { get; }

   public int[] Tokens { get; }

   /// <summary>
   /// Index in <see cref="Tokens"/> where each sentence begins.
   /// </summary>
   public int[] SentenceStarts { get; }

   /// <summary>
   /// Builds a corpus from sentences. A character outside the vocabulary throws
   /// <see cref="InvalidDataException"/> that names the sentence and the character.
   /// </summary>
   public static CorpusData FromSentences(IEnumerable<string> sentences, ITokenizer tokenizer)
   {
      ArgumentNullException.ThrowIfNull(sentences);
      ArgumentNullException.ThrowIfNull(tokenizer);
      var list = new List<string>();
      var tokens = new List<int>();
      var starts = new List<int>();
      var line = 0;
      foreach (var raw in sentences)
      {
         line++;
         var sentence = raw.Trim();
         if (sentence.Length == 0)
         {
            continue;
         }

         for (var i = 0; i < sentence.Length; i++)
         {
            if (CharTokenizer.Vocabulary.IndexOf(sentence[i]) < 0)
            {
               throw new InvalidDataException(
                   $"Corpus line {line} has the character '{sentence[i]}' (position {i + 1}), which is not in the vocabulary (a-z, space, period).");
            }
         }

         if (tokens.Count > 0)
         {
            tokens.Add(tokenizer.Encode(" ")[0]);
         }

         starts.Add(tokens.Count);
         tokens.AddRange(tokenizer.Encode(sentence));
         list.Add(sentence);
      }

      return new CorpusData(list, [.. tokens], [.. starts]);
   }

   /// <summary>
   /// Reads a corpus file with one sentence per line. Newlines are file formatting only, not data.
   /// </summary>
   public static CorpusData Load(string path, ITokenizer tokenizer)
   {
      if (!File.Exists(path))
      {
         throw new FileNotFoundException($"Corpus file not found: {path}. Create it with: make-corpus --seed 42 --out {path}", path);
      }

      return FromSentences(File.ReadAllLines(path), tokenizer);
   }

   /// <summary>
   /// Splits by sentence: the last <paramref name="validationFraction"/> of the sentences (at least one) are validation,
   /// the rest are training. The two parts share no sentence.
   /// </summary>
   public (CorpusData Training, CorpusData Validation) Split(double validationFraction, ITokenizer tokenizer)
   {
      if (validationFraction is <= 0 or >= 1)
      {
         throw new ArgumentOutOfRangeException(nameof(validationFraction), "The validation fraction must be between 0 and 1.");
      }

      if (Sentences.Count < 2)
      {
         throw new InvalidDataException("The corpus needs at least two sentences to make a training and a validation part.");
      }

      var validationCount = Math.Clamp((int)Math.Round(Sentences.Count * validationFraction), 1, Sentences.Count - 1);
      var cut = Sentences.Count - validationCount;
      return (FromSentences(Sentences.Take(cut), tokenizer), FromSentences(Sentences.Skip(cut), tokenizer));
   }

   /// <summary>
   /// Every window of <paramref name="length"/> tokens that starts at a sentence start and fits in the stream.
   /// </summary>
   public IReadOnlyList<int[]> Windows(int length)
   {
      ArgumentOutOfRangeException.ThrowIfLessThan(length, 2);
      var windows = new List<int[]>();
      foreach (var start in SentenceStarts)
      {
         if (start + length <= Tokens.Length)
         {
            windows.Add(Tokens[start..(start + length)]);
         }
      }

      if (windows.Count == 0)
      {
         throw new InvalidDataException($"The corpus is too small: no window of {length} characters fits after a sentence start.");
      }

      return windows;
   }

   /// <summary>
   /// A random window of <paramref name="length"/> tokens.
   /// It starts at a random sentence start,
   /// except that with probability <paramref name="anyStartFraction"/>
   /// it starts at a random position of the stream.
   /// Generation slides the context window, so after the first
   /// 16 characters the model sees text that does not begin at a
   /// sentence start.
   /// </summary>
   public int[] SampleWindow(DeterministicRandom rng, int length, double anyStartFraction = 0)
   {
      ArgumentNullException.ThrowIfNull(rng);

      if (anyStartFraction > 0 && rng.NextDouble() < anyStartFraction)
      {
         if (Tokens.Length < length)
         {
            throw new InvalidDataException($"The corpus is too small: no window of {length} characters fits.");
         }

         var start = (int)(rng.NextUInt64() % (ulong)(Tokens.Length - length + 1));
         return Tokens[start..(start + length)];
      }

      if (_cachedLength != length || _cachedWindows is null)
      {
         _cachedWindows = Windows(length);
         _cachedLength = length;
      }

      return _cachedWindows[(int)(rng.NextUInt64() % (ulong)_cachedWindows.Count)];
   }

   private IReadOnlyList<int[]>? _cachedWindows;

   private int _cachedLength;
}
