namespace Llm.Stories.Core.Linear;

/// <summary>The three matrix products a forward and backward pass need, on row-major
/// <see langword="float"/> buffers. The caller provides the output; nothing is allocated per
/// call. Inputs are never modified. With <c>accumulate</c> false the output is overwritten
/// (it may hold garbage before the call); with true the product is added to it.</summary>
public interface IMatMul
{
   string Name { get; }

   /// <summary><c>C[m,n] = A[m,k] · B[k,n]</c>.</summary>
   void Multiply(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false);

   /// <summary><c>C[m,n] = A[m,k] · B[n,k]ᵀ</c> (both operands are read along their rows).</summary>
   void MultiplyBT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false);

   /// <summary><c>C[m,n] = A[k,m]ᵀ · B[k,n]</c>.</summary>
   void MultiplyAT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false);
}

internal static class MatMulArgs
{
   /// <summary>Checks sizes and buffer lengths against the element counts the product form needs.</summary>
   public static void Check(int m, int k, int n, int aLength, int bLength, int cLength, int aExpected, int bExpected)
   {
      if (m < 1 || k < 1 || n < 1)
         throw new ArgumentOutOfRangeException(nameof(m), $"Sizes must be at least 1 (m={m}, k={k}, n={n}).");
      if (aLength < aExpected)
         throw new ArgumentException($"Buffer A holds {aLength} values, {aExpected} are needed.", "a");
      if (bLength < bExpected)
         throw new ArgumentException($"Buffer B holds {bLength} values, {bExpected} are needed.", "b");
      if (cLength < (long)m * n)
         throw new ArgumentException($"Output C holds {cLength} values, {(long)m * n} are needed.", "c");
   }
}
