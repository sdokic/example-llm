using Llm.Stories.Core.Training;
using System.Text;
using Llm.Stories.Core.Model;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Tests;

public class CheckpointTests : IDisposable
{
   private static readonly StoriesConfig Config = StoriesTestSupport.TinyConfig;

   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-ckpt-" + Guid.NewGuid().ToString("N"));

   public CheckpointTests() => Directory.CreateDirectory(_dir);

   public void Dispose() => Directory.Delete(_dir, recursive: true);

   private static (CheckpointHeader Header, StoriesWeights Weights, StoriesAdam Adam) Sample(int step, long seed)
   {
      var weights = StoriesTestSupport.RandomWeights(Config, seed);
      var adam = new StoriesAdam(weights.Data.Length) { Steps = step };
      var random = new Random((int)seed);
      for (var i = 0; i < adam.FirstMoment.Length; i++)
      {
         adam.FirstMoment[i] = (float)random.NextDouble();
         adam.SecondMoment[i] = (float)random.NextDouble();
      }

      var header = new CheckpointHeader(step, 7, new TrainOptions { Steps = 100, LearningRate = 0.01, WarmupSteps = 5 }, Config, "abc", 8.3, 5.5, 5.6, 12.5);
      return (header, weights, adam);
   }

   [Fact]
   public void WriteThenReadIsIdentical()
   {
      var (header, weights, adam) = Sample(30, 1);
      var path = Path.Combine(_dir, "a.ckpt");
      Checkpoint.Write(path, header, weights, adam);

      var read = Checkpoint.Read(path);

      Assert.Equal(header, read.Header);
      Assert.Equal(weights.Data, read.Weights);
      Assert.Equal(adam.FirstMoment, read.FirstMoment);
      Assert.Equal(adam.SecondMoment, read.SecondMoment);
      Assert.False(File.Exists(Checkpoint.TempPath(path)), "the temporary file is moved over, not left behind");
   }

   [Fact]
   public void ANewCheckpointReplacesTheOldOne()
   {
      var path = Path.Combine(_dir, "b.ckpt");
      var first = Sample(10, 1);
      var second = Sample(20, 2);
      Checkpoint.Write(path, first.Header, first.Weights, first.Adam);
      Checkpoint.Write(path, second.Header, second.Weights, second.Adam);

      Assert.Equal(20, Checkpoint.Read(path).Header.Step);
   }

   [Fact]
   public void ACrashBetweenWritingTheTemporaryFileAndMovingItLeavesTheOldCheckpointReadable()
   {
      var path = Path.Combine(_dir, "c.ckpt");
      var (header, weights, adam) = Sample(10, 1);
      Checkpoint.Write(path, header, weights, adam);
      var before = File.ReadAllBytes(path);

      // A crash while the next checkpoint is being written: half a temporary file next to the real one.
      var next = Sample(20, 2);
      Checkpoint.Write(Path.Combine(_dir, "scratch.ckpt"), next.Header, next.Weights, next.Adam);
      File.WriteAllBytes(Checkpoint.TempPath(path), File.ReadAllBytes(Path.Combine(_dir, "scratch.ckpt"))[..1000]);

      Assert.Equal(before, File.ReadAllBytes(path));
      Assert.Equal(10, Checkpoint.Read(path).Header.Step);

      // The next successful write cleans the leftover up.
      Checkpoint.Write(path, next.Header, next.Weights, next.Adam);
      Assert.Equal(20, Checkpoint.Read(path).Header.Step);
      Assert.False(File.Exists(Checkpoint.TempPath(path)));
   }

   [Fact]
   public void ATruncatedFileIsRefused()
   {
      var path = Path.Combine(_dir, "d.ckpt");
      var (header, weights, adam) = Sample(10, 1);
      Checkpoint.Write(path, header, weights, adam);
      var bytes = File.ReadAllBytes(path);

      File.WriteAllBytes(path, bytes[..^16]);
      Assert.Contains("truncated", Assert.Throws<InvalidDataException>(() => Checkpoint.Read(path)).Message);

      File.WriteAllBytes(path, bytes[..8]);
      Assert.Throws<InvalidDataException>(() => Checkpoint.Read(path));
   }

   [Fact]
   public void ExtraBytesWrongMagicWrongVersionAndBadHeadersAreRefused()
   {
      var path = Path.Combine(_dir, "e.ckpt");
      var (header, weights, adam) = Sample(10, 1);
      Checkpoint.Write(path, header, weights, adam);
      var good = File.ReadAllBytes(path);

      File.WriteAllBytes(path, [.. good, 1, 2, 3, 4]);
      Assert.Contains("extra", Assert.Throws<InvalidDataException>(() => Checkpoint.Read(path)).Message);

      var magic = (byte[])good.Clone();
      magic[0] = (byte)'X';
      File.WriteAllBytes(path, magic);
      Assert.Contains("magic", Assert.Throws<InvalidDataException>(() => Checkpoint.Read(path)).Message);

      var version = (byte[])good.Clone();
      version[4] = 9;
      File.WriteAllBytes(path, version);
      Assert.Contains("version", Assert.Throws<InvalidDataException>(() => Checkpoint.Read(path)).Message);

      var length = (byte[])good.Clone();
      BitConverter.GetBytes(int.MaxValue).CopyTo(length, 8);
      File.WriteAllBytes(path, length);
      Assert.Contains("header length", Assert.Throws<InvalidDataException>(() => Checkpoint.Read(path)).Message);

      // A header that is not JSON.
      var junk = Encoding.UTF8.GetBytes("not json at all");
      File.WriteAllBytes(path, [.. good[..8], .. BitConverter.GetBytes(junk.Length), .. junk, .. good[(12 + BitConverter.ToInt32(good, 8))..]]);
      Assert.Contains("JSON", Assert.Throws<InvalidDataException>(() => Checkpoint.Read(path)).Message);
   }
}
