using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading;

namespace ArkBlocks.Control
{
    public record TrainingProgress(string? Message, double Progress, string? Error);

    /// <summary>server/server.py에 모델 JSON을 보내고 학습 진행 상황을 받는다.</summary>
    public static class TrainingClient
    {
        private const string TrainUrl = "http://127.0.0.1:8000/train";
        private static readonly JsonSerializerOptions WebJson = new(JsonSerializerDefaults.Web);
        private static readonly HttpClient Http = new() { Timeout = Timeout.InfiniteTimeSpan };

        public static async IAsyncEnumerable<TrainingProgress> TrainAsync(
            string json, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            using var request = new HttpRequestMessage(HttpMethod.Post, TrainUrl)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json")
            };
            using var response = await Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
            using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cancellationToken));

            double progress = 0;
            while (await reader.ReadLineAsync(cancellationToken) is string line)
            {
                var update = JsonSerializer.Deserialize<TrainingProgress>(line, WebJson)!;
                if (update.Error != null) throw new InvalidOperationException(update.Error);
                progress = update.Progress;
                yield return update;
            }
            if (progress < 1) throw new IOException("학습 서버와의 연결이 끊겼습니다.");
        }
    }
}
