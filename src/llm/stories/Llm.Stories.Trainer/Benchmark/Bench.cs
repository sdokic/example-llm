using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using Llm.Stories.Core.Linear;

namespace Llm.Stories.Trainer.Benchmark;

public sealed record BenchOptions(
   int Rows = 2048,
   int DModel = 128,
   int Vocab = 4096,
   int Context = 128,
   int Threads = 0,
   int Repeats = 5,
   int Seed = 42,
   bool Reference = false,
   bool Candidates = true,
   bool Attention = true);

/// <summary>The <c>bench</c> command: GFLOPS per implementation at the shapes a stories model
/// multiplies, then tokens per second for a training-step workload at the candidate sizes.</summary>
public static class Bench
{
   /// <summary>Target length of one timed sample, so the clock resolution does not matter.</summary>
   private const double SampleSeconds = 0.03;

   private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

   public static int Run(BenchOptions o, TextWriter output)
   {
      var threads = o.Threads > 0 ? o.Threads : Environment.ProcessorCount;
      var implementations = new List<IMatMul>();
      if (o.Reference)
         implementations.Add(new ReferenceMatMul());
      implementations.AddRange(MatMulFactory.Available(threads));

      WriteHeader(o, threads, output);

      var d = o.DModel;
      var ff = 4 * d;
      var heads = Math.Max(1, d / 16);
      var headSize = d / heads;
      var t = o.Context;

      (string Name, Form Form, int M, int K, int N)[] shapes =
      [
         ("attention/output projection  [R,d]x[d,d]", Form.AB, o.Rows, d, d),
         ("feed-forward up              [R,d]x[d,4d]", Form.AB, o.Rows, d, ff),
         ("feed-forward down            [R,4d]x[4d,d]", Form.AB, o.Rows, ff, d),
         ("output layer (tied)          [R,d]x[V,d]T", Form.BT, o.Rows, d, o.Vocab),
         ("grad of input, output layer  [R,V]x[V,d]", Form.AB, o.Rows, o.Vocab, d),
         ("grad of weight, feed-forward [R,d]T x[R,4d]", Form.AT, d, o.Rows, ff),
         ("grad of embedding            [R,V]T x[R,d]", Form.AT, o.Vocab, o.Rows, d),
         ("grad of input, feed-forward  [R,4d]x[d,4d]T", Form.BT, o.Rows, ff, d),
         ("one attention head (scores)  [T,hs]x[T,hs]T", Form.BT, t, headSize, t),
      ];

      output.WriteLine();
      output.WriteLine("Matrix multiply, GFLOPS (2*m*n*k / seconds); median of the repeats, with min and max");
      output.WriteLine($"{"shape",-48} {"form",-4} {"m x k x n",-18} {"impl",-9} {"median",8} {"min",8} {"max",8} {"spread",7}");

      foreach (var (name, form, m, k, n) in shapes)
      {
         var (a, b, c) = Buffers(form, m, k, n, o.Seed);
         foreach (var impl in implementations)
         {
            var samples = Measure(() => Execute(impl, form, a, b, c, m, k, n), o.Repeats, impl is ReferenceMatMul);
            var flops = 2.0 * m * k * n;
            var gf = samples.Select(s => flops / s / 1e9).OrderBy(x => x).ToArray();
            var median = Median(gf);
            var spread = (gf[^1] - gf[0]) / median * 100;
            output.WriteLine(string.Create(Inv,
               $"{name,-48} {form,-4} {$"{m}x{k}x{n}",-18} {impl.Name,-9} {median,8:F1} {gf[0],8:F1} {gf[^1],8:F1} {spread,6:F0}%"));
         }
      }

      var shapesForStep = new List<ModelShape>();
      if (o.Candidates)
         shapesForStep.AddRange(ConfigCandidates.All);
      else
         shapesForStep.Add(new ModelShape("custom", 1, d, ff, t, o.Vocab, heads));

      output.WriteLine();
      output.WriteLine("Training-step workload: forward + backward multiplies of all blocks and the tied output layer.");
      output.WriteLine("Elementwise work (LayerNorm, GELU, softmax, Adam) is not included, so real training will be slower.");
      if (!o.Attention)
         output.WriteLine("Attention score and context products are left out (--no-attention): only the dense layers are timed.");
      output.WriteLine($"{"config",-8} {"blocks",6} {"d",5} {"ff",5} {"T",4} {"vocab",6} {"params",10} {"impl",-9} {"tokens/s",10} {"min",9} {"max",9} {"GFLOPS",8} {"h/10M tok",10} {"h/30M tok",10}");

      foreach (var shape in shapesForStep)
      {
         foreach (var impl in implementations)
         {
            // The reference is for tests, not for sizing a model: a step would take minutes.
            if (impl is ReferenceMatMul && o.Candidates)
               continue;

            var workload = new StepWorkload(impl, shape, o.Rows, threads, o.Seed, o.Attention);
            var samples = Measure(workload.Run, o.Repeats, impl is ReferenceMatMul);
            var tps = samples.Select(s => workload.Tokens / s).OrderBy(x => x).ToArray();
            var median = Median(tps);
            var gflops = workload.FlopsPerStep / (workload.Tokens / median) / 1e9;
            var hours10 = 10e6 / median / 3600;
            var hours30 = 30e6 / median / 3600;
            output.WriteLine(string.Create(Inv,
               $"{shape.Name,-8} {shape.Blocks,6} {shape.DModel,5} {shape.FeedForward,5} {shape.Context,4} {shape.Vocab,6} {shape.Parameters,10:N0} {impl.Name,-9} {median,10:F0} {tps[0],9:F0} {tps[^1],9:F0} {gflops,8:F1} {hours10,10:F1} {hours30,10:F1}"));
         }
      }

      output.WriteLine();
      output.WriteLine(string.Create(Inv, $"Peak working set: {Process.GetCurrentProcess().PeakWorkingSet64 / 1024.0 / 1024.0:F0} MiB"));
      return 0;
   }

   private enum Form { AB, BT, AT }

   private static void WriteHeader(BenchOptions o, int threads, TextWriter output)
   {
      output.WriteLine("Llm.Stories matrix-multiply benchmark");
#if DEBUG
      output.WriteLine("WARNING: this is a Debug build. The numbers mean nothing; run with -c Release.");
#endif
      output.WriteLine(string.Create(Inv,
         $"cores (logical): {Environment.ProcessorCount}, threads used (managed): {threads}, native mkl available: {MklMatMul.TryCreate() is not null}, vector width: {Vector<float>.Count} floats, hardware accelerated: {Vector.IsHardwareAccelerated}"));
      output.WriteLine(string.Create(Inv,
         $"rows {o.Rows}, d_model {o.DModel}, vocabulary {o.Vocab}, context {o.Context}, repeats {o.Repeats}, seed {o.Seed}"));
   }

   private static (float[] A, float[] B, float[] C) Buffers(Form form, int m, int k, int n, int seed)
   {
      var random = new Random(seed);
      float[] Fill(int count)
      {
         var values = new float[count];
         for (var i = 0; i < count; i++)
            values[i] = (float)(random.NextDouble() * 2 - 1) * 0.1f;
         return values;
      }

      _ = form; // every form reads m*k values of A and k*n of B; only the layout differs
      return (Fill(m * k), Fill(k * n), new float[m * n]);
   }

   private static void Execute(IMatMul impl, Form form, float[] a, float[] b, float[] c, int m, int k, int n)
   {
      switch (form)
      {
         case Form.AB: impl.Multiply(a, b, c, m, k, n); break;
         case Form.BT: impl.MultiplyBT(a, b, c, m, k, n); break;
         default: impl.MultiplyAT(a, b, c, m, k, n); break;
      }
   }

   /// <summary>Seconds per call for each of <paramref name="repeats"/> samples. One warm-up call
   /// first; each sample repeats the call enough times to last about 30 ms.</summary>
   private static double[] Measure(Action action, int repeats, bool single)
   {
      action();
      var probe = Stopwatch.StartNew();
      action();
      var once = Math.Max(probe.Elapsed.TotalSeconds, 1e-7);
      var iterations = single ? 1 : (int)Math.Clamp(Math.Ceiling(SampleSeconds / once), 1, 2000);

      var samples = new double[repeats];
      for (var r = 0; r < repeats; r++)
      {
         var watch = Stopwatch.StartNew();
         for (var i = 0; i < iterations; i++)
            action();
         samples[r] = watch.Elapsed.TotalSeconds / iterations;
      }

      return samples;
   }

   private static double Median(double[] sorted) =>
      sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
}
