namespace Llm.Stories.Core.Sampling;

/// <summary>SplitMix64 generator. Used instead of <see cref="Random"/> so a seed gives the same
/// sequence on every runtime version. Same algorithm as the tiny model's generator in
/// <c>Llm.Core</c>, copied so the two projects stay independent.</summary>
public sealed class DeterministicRandom
{
   private ulong _state;

   public DeterministicRandom(long seed) => _state = unchecked((ulong)seed);

   public ulong NextUInt64()
   {
      unchecked
      {
         _state += 0x9E3779B97F4A7C15UL;
         var z = _state;
         z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
         z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
         return z ^ (z >> 31);
      }
   }

   /// <summary>A double in [0, 1) with 53 random bits.</summary>
   public double NextDouble() => (NextUInt64() >> 11) * (1.0 / (1UL << 53));

   /// <summary>A standard normal value (Box-Muller).</summary>
   public double NextGaussian()
   {
      var u1 = 1.0 - NextDouble(); // in (0, 1], so the log is finite
      var u2 = NextDouble();
      return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
   }
}
