namespace Llm.Stories.Trainer.Data;

/// <summary>Chooses training and validation windows. A window is <c>context + 1</c> consecutive
/// tokens: the first <c>context</c> are the inputs and the last <c>context</c> (shifted by one) are the
/// targets, so every position predicts the next token.
/// <para>Window <c>i</c> of step <c>s</c> starts at a position that is a stateless hash of
/// <c>(seed, s, i)</c>, not a draw from a running generator, so a resumed run takes exactly the windows
/// an uninterrupted run would and nothing has to be saved.</para></summary>
public static class WindowSampler
{
   /// <summary>Start of window <paramref name="index"/> of step <paramref name="step"/>, in
   /// <c>[0, tokenCount - context - 1]</c>.</summary>
   public static long Start(long seed, int step, int index, long tokenCount, int context)
   {
      var range = tokenCount - context; // number of valid starts
      if (range < 1)
         throw new ArgumentException($"{tokenCount} tokens are fewer than one window of {context + 1}.", nameof(tokenCount));

      var h = Mix(unchecked((ulong)seed) + 0x9E3779B97F4A7C15UL);
      h = Mix(h ^ unchecked((ulong)(uint)step));
      h = Mix(h ^ unchecked((ulong)(uint)index) ^ 0xD1B54A32D192ED03UL);
      return (long)(h % (ulong)range);
   }

   /// <summary>Fills <paramref name="inputs"/> and <paramref name="targets"/> (<c>batch x context</c>
   /// values, window after window) for one training step.</summary>
   public static void FillBatch(TokenFileReader tokens, long seed, int step, int batch, int context, int[] inputs, int[] targets)
   {
      for (var i = 0; i < batch; i++)
         FillWindow(tokens, Start(seed, step, i, tokens.Length, context), context, inputs.AsSpan(i * context, context), targets.AsSpan(i * context, context));
   }

   public static void FillWindow(TokenFileReader tokens, long start, int context, Span<int> inputs, Span<int> targets)
   {
      var window = tokens.Window(start, context + 1);
      for (var p = 0; p < context; p++)
      {
         inputs[p] = window[p];
         targets[p] = window[p + 1];
      }
   }

   /// <summary>Fixed validation starts: <paramref name="count"/> evenly spaced positions from the first
   /// window to the last one that fits. The same for every call, so validation losses are comparable
   /// between steps and between runs. With fewer valid starts than windows, every start is used once.</summary>
   public static long[] ValidationStarts(long tokenCount, int context, int count)
   {
      var range = tokenCount - context;
      if (range < 1)
         throw new ArgumentException($"{tokenCount} tokens are fewer than one window of {context + 1}.", nameof(tokenCount));
      if (count < 1)
         throw new ArgumentOutOfRangeException(nameof(count), count, "At least one window.");

      var n = (int)Math.Min(count, range);
      var starts = new long[n];
      for (var k = 0; k < n; k++)
         starts[k] = n == 1 ? 0 : k * (range - 1) / (n - 1);
      return starts;
   }

   private static ulong Mix(ulong z)
   {
      unchecked
      {
         z += 0x9E3779B97F4A7C15UL;
         z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
         z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
         return z ^ (z >> 31);
      }
   }
}
