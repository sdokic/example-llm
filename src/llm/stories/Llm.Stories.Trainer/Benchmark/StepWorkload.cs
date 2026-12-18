using Llm.Stories.Core.Linear;

namespace Llm.Stories.Trainer.Benchmark;

/// <summary>A synthetic training step: the matrix products one forward and backward pass of a
/// decoder block stack performs, plus the tied output layer, on random data. It is not a model.
/// It leaves out the cheap elementwise work (LayerNorm, GELU, softmax, optimizer), so a real step
/// will be somewhat slower than this estimate.</summary>
public sealed class StepWorkload
{
   private readonly IMatMul _mm;
   private readonly ModelShape _shape;
   private readonly int _rows;
   private readonly int _threads;
   private readonly Random _random;
   private readonly bool _includeAttention;

   private float[] _a = [];
   private float[] _b = [];
   private float[] _c = [];
   private readonly ThreadLocal<float[]> _attentionOutput;
   private long _flops;

   public StepWorkload(IMatMul mm, ModelShape shape, int rows, int threads, int seed, bool includeAttention = true)
   {
      if (rows % shape.Context != 0)
         throw new ArgumentException($"Rows ({rows}) must be a multiple of the context ({shape.Context}).", nameof(rows));
      if (shape.DModel % shape.Heads != 0)
         throw new ArgumentException("d_model must be a multiple of the head count.", nameof(shape));

      _mm = mm;
      _shape = shape;
      _rows = rows;
      _threads = threads;
      _includeAttention = includeAttention;
      _random = new Random(seed);
      _attentionOutput = new ThreadLocal<float[]>(() => new float[shape.Context * shape.Context]);

      // Size the buffers once with a dry pass so timed runs allocate nothing.
      Run();
      FlopsPerStep = _flops;
   }

   public long FlopsPerStep { get; }

   public int Tokens => _rows;

   /// <summary>Runs one step's multiplies. Safe to call repeatedly.</summary>
   public void Run()
   {
      _flops = 0;
      var s = _shape;
      var r = _rows;
      var d = s.DModel;
      var ff = s.FeedForward;

      for (var block = 0; block < s.Blocks; block++)
      {
         // Forward.
         Linear(r, d, 3 * d);
         Attention(forward: true);
         Linear(r, d, d);
         Linear(r, d, ff);
         Linear(r, ff, d);

         // Backward (reverse order does not change the cost).
         LinearBackward(r, ff, d);
         LinearBackward(r, d, ff);
         LinearBackward(r, d, d);
         Attention(forward: false);
         LinearBackward(r, d, 3 * d);
      }

      // Tied output layer: logits = X · Eᵀ, then dX = dLogits · E and dE = dLogitsᵀ · X.
      Op(Kind.BT, r, d, s.Vocab);
      Op(Kind.AB, r, s.Vocab, d);
      Op(Kind.AT, s.Vocab, r, d);
   }

   private enum Kind { AB, BT, AT }

   /// <summary>Y[r,n] = X[r,k] · W[k,n].</summary>
   private void Linear(int rows, int k, int n) => Op(Kind.AB, rows, k, n);

   /// <summary>dX[r,k] = dY[r,n] · W[k,n]ᵀ and dW[k,n] = X[r,k]ᵀ · dY[r,n].</summary>
   private void LinearBackward(int rows, int k, int n)
   {
      Op(Kind.BT, rows, n, k);
      Op(Kind.AT, k, rows, n);
   }

   private void Attention(bool forward)
   {
      if (!_includeAttention)
         return;

      var t = _shape.Context;
      var hd = _shape.HeadSize;
      var jobs = _rows / t * _shape.Heads;

      // Each job is small and runs serially inside; the jobs are spread over the threads.
      // Inputs are shared read-only; each thread writes into its own output buffer.
      void Job(int _)
      {
         var c = _attentionOutput.Value!;
         if (forward)
         {
            Dot(Kind.BT, t, hd, t, c);   // scores = Q · Kᵀ
            Dot(Kind.AB, t, t, hd, c);   // context = P · V
         }
         else
         {
            Dot(Kind.BT, t, hd, t, c);   // dP = dO · Vᵀ
            Dot(Kind.AT, t, t, hd, c);   // dV = Pᵀ · dO
            Dot(Kind.AB, t, t, hd, c);   // dQ = dS · K
            Dot(Kind.AT, t, t, hd, c);   // dK = dSᵀ · Q
         }
      }

      EnsureBuffers(t * t, t * t, t * t);
      if (_threads > 1)
         Parallel.For(0, jobs, new ParallelOptions { MaxDegreeOfParallelism = _threads }, Job);
      else
         for (var j = 0; j < jobs; j++)
            Job(j);

      var products = forward ? 2L : 4L;
      _flops += 2L * t * hd * t * products * jobs;
   }

   private void Op(Kind kind, int m, int k, int n)
   {
      EnsureBuffers(m * k, k * n, m * n);
      Dot(kind, m, k, n, _c);
      _flops += 2L * m * k * n;
   }

   private void Dot(Kind kind, int m, int k, int n, float[] output)
   {
      var a = _a.AsMemory(0, m * k);
      var b = _b.AsMemory(0, k * n);
      var c = output.AsMemory(0, m * n);

      switch (kind)
      {
         case Kind.AB: _mm.Multiply(a, b, c, m, k, n); break;
         case Kind.BT: _mm.MultiplyBT(a, b, c, m, k, n); break;
         default: _mm.MultiplyAT(a, b, c, m, k, n); break;
      }
   }

   private void EnsureBuffers(int a, int b, int c)
   {
      _a = Grow(_a, a, fill: true);
      _b = Grow(_b, b, fill: true);
      _c = Grow(_c, c, fill: false);
   }

   private float[] Grow(float[] buffer, int size, bool fill)
   {
      if (buffer.Length >= size)
         return buffer;

      var grown = new float[size];
      if (fill)
         for (var i = 0; i < grown.Length; i++)
            grown[i] = (float)(_random.NextDouble() * 2 - 1) * 0.1f;
      return grown;
   }
}
