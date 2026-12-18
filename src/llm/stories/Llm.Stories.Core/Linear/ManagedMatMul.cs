using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Llm.Stories.Core.Linear;

/// <summary>Managed implementation: register-blocked micro-kernels over <see cref="Vector{T}"/>
/// with fused multiply-add, and output tiles spread over threads. The transposed forms are
/// handled by strides and loop order, never by copying a matrix.</summary>
public sealed class ManagedMatMul : IMatMul
{
   private static readonly int W = Vector<float>.Count;

   // Output tile handled by one task. Rows are a multiple of the 4-row micro-kernel and
   // columns of two vectors, so a tile is made of whole micro-kernels except at the edges.
   private const int TileRows = 32;
   private const int TileCols = 64;
   private const int DotTileRows = 32;
   private const int DotTileCols = 128;

   // Below this many multiply-adds the call runs on the calling thread: starting tasks would cost more.
   private const long ParallelThreshold = 1L << 20;

   public ManagedMatMul(int? threads = null)
   {
      Threads = Math.Max(1, threads ?? Environment.ProcessorCount);
   }

   public string Name => "managed";

   public int Threads { get; }

   public void Multiply(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, m * k, k * n);
      Strided(a, b, c, m, k, n, accumulate, aRowStride: k, aDepthStride: 1);
   }

   public void MultiplyAT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, k * m, k * n);
      Strided(a, b, c, m, k, n, accumulate, aRowStride: 1, aDepthStride: m);
   }

   public void MultiplyBT(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n, bool accumulate = false)
   {
      MatMulArgs.Check(m, k, n, a.Length, b.Length, c.Length, m * k, n * k);

      var colTiles = (n + DotTileCols - 1) / DotTileCols;
      var tiles = (m + DotTileRows - 1) / DotTileRows * colTiles;

      void Tile(int t)
      {
         var r0 = t / colTiles * DotTileRows;
         var c0 = t % colTiles * DotTileCols;
         DotTile(a.Span, b.Span, c.Span, k, n, r0, Math.Min(r0 + DotTileRows, m), c0, Math.Min(c0 + DotTileCols, n), accumulate);
      }

      RunTiles(tiles, (long)m * k * n, Tile);
   }

   private void Strided(ReadOnlyMemory<float> a, ReadOnlyMemory<float> b, Memory<float> c, int m, int k, int n,
      bool accumulate, int aRowStride, int aDepthStride)
   {
      var colTiles = (n + TileCols - 1) / TileCols;
      var tiles = (m + TileRows - 1) / TileRows * colTiles;

      void Tile(int t)
      {
         var r0 = t / colTiles * TileRows;
         var c0 = t % colTiles * TileCols;
         ProductTile(a.Span, b.Span, c.Span, k, n, aRowStride, aDepthStride, r0, Math.Min(r0 + TileRows, m), c0, Math.Min(c0 + TileCols, n), accumulate);
      }

      RunTiles(tiles, (long)m * k * n, Tile);
   }

   private void RunTiles(int tiles, long work, Action<int> tile)
   {
      if (Threads == 1 || tiles == 1 || work < ParallelThreshold)
      {
         for (var t = 0; t < tiles; t++)
            tile(t);
         return;
      }

      Parallel.For(0, tiles, new ParallelOptions { MaxDegreeOfParallelism = Threads }, tile);
   }

   /// <summary>Fills output rows [r0,r1) x columns [c0,c1) of <c>C = A·B</c> where A is read as
   /// <c>a[i*aRowStride + p*aDepthStride]</c> and B is row-major with n columns.</summary>
   private static void ProductTile(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int k, int n,
      int aRowStride, int aDepthStride, int r0, int r1, int c0, int c1, bool accumulate)
   {
      ref var ra = ref MemoryMarshal.GetReference(a);
      ref var rb = ref MemoryMarshal.GetReference(b);
      ref var rc = ref MemoryMarshal.GetReference(c);

      var wide = c0 + (c1 - c0) / (2 * W) * (2 * W);

      for (var j = c0; j < wide; j += 2 * W)
      {
         var i = r0;
         for (; i + 4 <= r1; i += 4)
            Kernel4(ref ra, ref rb, ref rc, k, n, aRowStride, aDepthStride, i, j, accumulate);
         for (; i < r1; i++)
            Kernel1(ref ra, ref rb, ref rc, k, n, aRowStride, aDepthStride, i, j, accumulate);
      }

      // Columns that do not fill two vectors: plain loops.
      for (var j = wide; j < c1; j++)
      {
         for (var i = r0; i < r1; i++)
         {
            var sum = 0f;
            for (var p = 0; p < k; p++)
               sum += Unsafe.Add(ref ra, i * aRowStride + p * aDepthStride) * Unsafe.Add(ref rb, p * n + j);
            Put(ref rc, i * n + j, sum, accumulate);
         }
      }
   }

   [MethodImpl(MethodImplOptions.AggressiveInlining)]
   private static void Kernel4(ref float a, ref float b, ref float c, int k, int n, int aRowStride, int aDepthStride,
      int i, int j, bool accumulate)
   {
      var c00 = Vector<float>.Zero;
      var c01 = Vector<float>.Zero;
      var c10 = Vector<float>.Zero;
      var c11 = Vector<float>.Zero;
      var c20 = Vector<float>.Zero;
      var c21 = Vector<float>.Zero;
      var c30 = Vector<float>.Zero;
      var c31 = Vector<float>.Zero;

      var a0 = i * aRowStride;
      var a1 = a0 + aRowStride;
      var a2 = a1 + aRowStride;
      var a3 = a2 + aRowStride;
      var bi = j;

      for (var p = 0; p < k; p++)
      {
         var b0 = Vector.LoadUnsafe(ref b, (nuint)bi);
         var b1 = Vector.LoadUnsafe(ref b, (nuint)(bi + W));

         var x = new Vector<float>(Unsafe.Add(ref a, a0));
         c00 = Vector.FusedMultiplyAdd(x, b0, c00);
         c01 = Vector.FusedMultiplyAdd(x, b1, c01);
         x = new Vector<float>(Unsafe.Add(ref a, a1));
         c10 = Vector.FusedMultiplyAdd(x, b0, c10);
         c11 = Vector.FusedMultiplyAdd(x, b1, c11);
         x = new Vector<float>(Unsafe.Add(ref a, a2));
         c20 = Vector.FusedMultiplyAdd(x, b0, c20);
         c21 = Vector.FusedMultiplyAdd(x, b1, c21);
         x = new Vector<float>(Unsafe.Add(ref a, a3));
         c30 = Vector.FusedMultiplyAdd(x, b0, c30);
         c31 = Vector.FusedMultiplyAdd(x, b1, c31);

         a0 += aDepthStride;
         a1 += aDepthStride;
         a2 += aDepthStride;
         a3 += aDepthStride;
         bi += n;
      }

      Store(ref c, i * n + j, c00, c01, accumulate);
      Store(ref c, (i + 1) * n + j, c10, c11, accumulate);
      Store(ref c, (i + 2) * n + j, c20, c21, accumulate);
      Store(ref c, (i + 3) * n + j, c30, c31, accumulate);
   }

   [MethodImpl(MethodImplOptions.AggressiveInlining)]
   private static void Kernel1(ref float a, ref float b, ref float c, int k, int n, int aRowStride, int aDepthStride,
      int i, int j, bool accumulate)
   {
      var c0 = Vector<float>.Zero;
      var c1 = Vector<float>.Zero;
      var ai = i * aRowStride;
      var bi = j;

      for (var p = 0; p < k; p++)
      {
         var x = new Vector<float>(Unsafe.Add(ref a, ai));
         c0 = Vector.FusedMultiplyAdd(x, Vector.LoadUnsafe(ref b, (nuint)bi), c0);
         c1 = Vector.FusedMultiplyAdd(x, Vector.LoadUnsafe(ref b, (nuint)(bi + W)), c1);
         ai += aDepthStride;
         bi += n;
      }

      Store(ref c, i * n + j, c0, c1, accumulate);
   }

   [MethodImpl(MethodImplOptions.AggressiveInlining)]
   private static void Store(ref float c, int index, Vector<float> v0, Vector<float> v1, bool accumulate)
   {
      if (accumulate)
      {
         v0 += Vector.LoadUnsafe(ref c, (nuint)index);
         v1 += Vector.LoadUnsafe(ref c, (nuint)(index + W));
      }

      v0.StoreUnsafe(ref c, (nuint)index);
      v1.StoreUnsafe(ref c, (nuint)(index + W));
   }

   /// <summary>Output rows [r0,r1) x columns [c0,c1) of <c>C = A·Bᵀ</c>: every cell is a dot
   /// product of two contiguous rows. Two rows by four columns at a time.</summary>
   private static void DotTile(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int k, int n,
      int r0, int r1, int c0, int c1, bool accumulate)
   {
      ref var ra = ref MemoryMarshal.GetReference(a);
      ref var rb = ref MemoryMarshal.GetReference(b);
      ref var rc = ref MemoryMarshal.GetReference(c);

      var kv = k / W * W;

      var i = r0;
      for (; i + 2 <= r1; i += 2)
      {
         var j = c0;
         for (; j + 4 <= c1; j += 4)
            Dot2x4(ref ra, ref rb, ref rc, k, kv, n, i, j, accumulate);
         for (; j < c1; j++)
         {
            Dot1x1(ref ra, ref rb, ref rc, k, kv, n, i, j, accumulate);
            Dot1x1(ref ra, ref rb, ref rc, k, kv, n, i + 1, j, accumulate);
         }
      }

      for (; i < r1; i++)
         for (var j = c0; j < c1; j++)
            Dot1x1(ref ra, ref rb, ref rc, k, kv, n, i, j, accumulate);
   }

   [MethodImpl(MethodImplOptions.AggressiveInlining)]
   private static void Dot2x4(ref float a, ref float b, ref float c, int k, int kv, int n, int i, int j, bool accumulate)
   {
      var s00 = Vector<float>.Zero;
      var s01 = Vector<float>.Zero;
      var s02 = Vector<float>.Zero;
      var s03 = Vector<float>.Zero;
      var s10 = Vector<float>.Zero;
      var s11 = Vector<float>.Zero;
      var s12 = Vector<float>.Zero;
      var s13 = Vector<float>.Zero;

      var ia0 = i * k;
      var ia1 = ia0 + k;
      var ib0 = j * k;
      var ib1 = ib0 + k;
      var ib2 = ib1 + k;
      var ib3 = ib2 + k;

      for (var p = 0; p < kv; p += W)
      {
         var x0 = Vector.LoadUnsafe(ref a, (nuint)(ia0 + p));
         var x1 = Vector.LoadUnsafe(ref a, (nuint)(ia1 + p));
         var y = Vector.LoadUnsafe(ref b, (nuint)(ib0 + p));
         s00 = Vector.FusedMultiplyAdd(x0, y, s00);
         s10 = Vector.FusedMultiplyAdd(x1, y, s10);
         y = Vector.LoadUnsafe(ref b, (nuint)(ib1 + p));
         s01 = Vector.FusedMultiplyAdd(x0, y, s01);
         s11 = Vector.FusedMultiplyAdd(x1, y, s11);
         y = Vector.LoadUnsafe(ref b, (nuint)(ib2 + p));
         s02 = Vector.FusedMultiplyAdd(x0, y, s02);
         s12 = Vector.FusedMultiplyAdd(x1, y, s12);
         y = Vector.LoadUnsafe(ref b, (nuint)(ib3 + p));
         s03 = Vector.FusedMultiplyAdd(x0, y, s03);
         s13 = Vector.FusedMultiplyAdd(x1, y, s13);
      }

      var r00 = Vector.Sum(s00);
      var r01 = Vector.Sum(s01);
      var r02 = Vector.Sum(s02);
      var r03 = Vector.Sum(s03);
      var r10 = Vector.Sum(s10);
      var r11 = Vector.Sum(s11);
      var r12 = Vector.Sum(s12);
      var r13 = Vector.Sum(s13);

      for (var p = kv; p < k; p++)
      {
         var x0 = Unsafe.Add(ref a, ia0 + p);
         var x1 = Unsafe.Add(ref a, ia1 + p);
         var y0 = Unsafe.Add(ref b, ib0 + p);
         var y1 = Unsafe.Add(ref b, ib1 + p);
         var y2 = Unsafe.Add(ref b, ib2 + p);
         var y3 = Unsafe.Add(ref b, ib3 + p);
         r00 += x0 * y0;
         r01 += x0 * y1;
         r02 += x0 * y2;
         r03 += x0 * y3;
         r10 += x1 * y0;
         r11 += x1 * y1;
         r12 += x1 * y2;
         r13 += x1 * y3;
      }

      Put(ref c, i * n + j, r00, accumulate);
      Put(ref c, i * n + j + 1, r01, accumulate);
      Put(ref c, i * n + j + 2, r02, accumulate);
      Put(ref c, i * n + j + 3, r03, accumulate);
      Put(ref c, (i + 1) * n + j, r10, accumulate);
      Put(ref c, (i + 1) * n + j + 1, r11, accumulate);
      Put(ref c, (i + 1) * n + j + 2, r12, accumulate);
      Put(ref c, (i + 1) * n + j + 3, r13, accumulate);
   }

   private static void Dot1x1(ref float a, ref float b, ref float c, int k, int kv, int n, int i, int j, bool accumulate)
   {
      var s = Vector<float>.Zero;
      var ia = i * k;
      var ib = j * k;
      for (var p = 0; p < kv; p += W)
         s = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref a, (nuint)(ia + p)), Vector.LoadUnsafe(ref b, (nuint)(ib + p)), s);

      var r = Vector.Sum(s);
      for (var p = kv; p < k; p++)
         r += Unsafe.Add(ref a, ia + p) * Unsafe.Add(ref b, ib + p);

      Put(ref c, i * n + j, r, accumulate);
   }

   [MethodImpl(MethodImplOptions.AggressiveInlining)]
   private static void Put(ref float c, int index, float value, bool accumulate)
   {
      ref var cell = ref Unsafe.Add(ref c, index);
      cell = accumulate ? cell + value : value;
   }
}
