---
name: dotnet-webapi
description: >
  Guides creation and modification of ASP.NET Core Web API endpoints with
  correct HTTP semantics, OpenAPI metadata, and error handling.
  USE FOR: adding new API endpoints (controllers or minimal APIs), wiring up
  OpenAPI/Swagger, creating .http test files, setting up global error handling
  middleware.
  DO NOT USE FOR: general C# coding style, EF Core data access or query
  optimization (use optimizing-ef-core-queries), frontend/Blazor work, gRPC
  services, or SignalR hubs.
license: MIT
---

# ASP.NET Core Web API

Produce well-structured ASP.NET Core Web API endpoints with proper HTTP
semantics, OpenAPI documentation, and error handling. Inspect `Program.cs` and
existing endpoints first so new code follows the project's conventions.

In the `llm` repo, also load the `add-api-endpoint` skill: it holds the
project rules and covers SignalR hubs and streaming, which this skill does not.

## Step 1: Pick the API style

Search for `ControllerBase` / `[ApiController]` and for `app.MapGet`/`MapPost`/etc.
Continue with whichever exists. In a new project, default to **minimal APIs**
unless the user asks for controllers. Never mix styles.

## Step 2: Define request and response types

Use dedicated DTOs; never expose EF Core entities.

- **`sealed record` for every DTO.** Responses are positional records. Requests
  use `init` properties with `required` so data annotations work.
- **Names:** `Create{Entity}Request`, `Update{Entity}Request`, `{Entity}Response`,
  `{Entity}ListResponse`.
- **XML `<summary>` comments on every DTO.** They flow into the OpenAPI document.
- **`DateTimeOffset`, never `DateTime`.**
- **Enums serialize as strings** (see Step 4) unless the user asks for integers.
- **No mutable `{ get; set; }` DTOs.**

```csharp
/// <summary>Represents a product returned by the API.</summary>
public sealed record ProductResponse(int Id, string Name, decimal Price, DateTimeOffset CreatedAt);

/// <summary>Payload for creating a new product.</summary>
public sealed record CreateProductRequest
{
    [Required, MaxLength(200)] public required string Name { get; init; }
    [Range(0.01, 999999.99)]   public required decimal Price { get; init; }
}
```

**Minimal API validation is opt-in.** On .NET 10, call
`builder.Services.AddValidation();` so data annotations are checked and a `400`
validation problem is returned. Controllers validate automatically.

**JSON strictness.** For existing APIs do not tighten serialization unless the
project already does or the user asks. For new projects or on request:

```csharp
builder.Services.ConfigureHttpJsonOptions(o =>
{
    o.SerializerOptions.NumberHandling = JsonNumberHandling.Strict;
    o.SerializerOptions.PropertyNameCaseInsensitive = false;
    o.SerializerOptions.AllowDuplicateProperties = false;
    o.SerializerOptions.DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull;
});
```

## Step 3: Implement the endpoints

**Organize minimal APIs by resource:** one static class per resource
(`ProductEndpoints`) with a `Map<Resource>(this WebApplication app)` extension,
called from `Program.cs`.

**Prefer `TypedResults`.** When a handler returns several result types, give the
lambda an explicit `Results<T1, T2>` return type. A bare ternary of
`TypedResults.Ok(x)` / `TypedResults.NotFound()` fails with `CS1593`. With 7 or
more branches, the `Results` factory (`IResult`) is acceptable.

**Status codes**

| Operation | Success | Common errors |
|-----------|---------|---------------|
| GET single | `200` | `404` |
| GET list | `200` | none |
| POST create | `201` with `Location` header | `400`, `409` |
| PUT | `200` | `400`, `404` |
| PATCH | `200` | `400`, `404` |
| DELETE | `204` | `404`, `409` |

POST returns `201` with `Location`: controllers use `CreatedAtAction(...)`,
minimal APIs use `TypedResults.Created($"/api/products/{id}", response)`.

**`CancellationToken`** goes in every endpoint signature and is forwarded to all
async calls.

```csharp
app.MapGet("/api/products/{id}", async Task<Results<Ok<ProductResponse>, NotFound>> (
    int id, IProductService service, CancellationToken ct) =>
{
    var product = await service.GetByIdAsync(id, ct);
    return product is null ? TypedResults.NotFound() : TypedResults.Ok(product);
});
```

## Step 4: Wire up OpenAPI

Check whether OpenAPI is already configured. On .NET 9+ use the built-in
`builder.Services.AddOpenApi()` and `app.MapOpenApi()` (development only). **Do
not add any `Swashbuckle.*` package** on .NET 9+ (compatibility problems with
.NET 10 OpenAPI types). Keep it only if the project already has it.

Describe each endpoint:

```csharp
app.MapGet("/api/products/{id}", handler)
    .WithName("GetProductById")
    .WithSummary("Get a product by ID")
    .WithDescription("Returns the full product details including category.")
    .Produces<ProductResponse>(StatusCodes.Status200OK)
    .Produces(StatusCodes.Status404NotFound);
```

Serialize enums as strings (minimal APIs and controllers use different options):

```csharp
builder.Services.ConfigureHttpJsonOptions(o =>
    o.SerializerOptions.Converters.Add(new JsonStringEnumConverter()));          // minimal APIs

builder.Services.AddControllers().AddJsonOptions(o =>
    o.JsonSerializerOptions.Converters.Add(new JsonStringEnumConverter()));      // controllers
```

## Step 5: Error handling

No try/catch in endpoints. Use global handling that returns RFC 7807 Problem Details.

```csharp
builder.Services.AddProblemDetails();
app.UseExceptionHandler();
app.UseStatusCodePages();
```

For custom exception-to-status mapping, implement `IExceptionHandler`, register it
with `AddExceptionHandler<T>()` and place the class in a `Middleware/` folder:

```csharp
internal sealed class ApiExceptionHandler(ILogger<ApiExceptionHandler> logger) : IExceptionHandler
{
    public async ValueTask<bool> TryHandleAsync(HttpContext ctx, Exception ex, CancellationToken ct)
    {
        var (status, title) = ex switch
        {
            KeyNotFoundException => (StatusCodes.Status404NotFound, "Not Found"),
            ArgumentException => (StatusCodes.Status400BadRequest, "Bad Request"),
            InvalidOperationException => (StatusCodes.Status409Conflict, "Conflict"),
            _ => (0, (string?)null)
        };
        if (status == 0) return false;                 // default handler deals with it

        logger.LogWarning(ex, "Handled API exception: {Title}", title); // returning true hides it from diagnostics
        ctx.Response.StatusCode = status;
        // Detail is a safe message; never put ex.Message here (may leak internals).
        await ctx.Response.WriteAsJsonAsync(
            new ProblemDetails { Status = status, Title = title, Detail = title, Instance = ctx.Request.Path }, ct);
        return true;
    }
}
```

## Step 6: Service layer

Endpoints do not touch data stores or domain logic directly. Put that behind a
service interface, implement it in a sealed class (it also owns mapping to DTOs),
and register the interface:
`builder.Services.AddScoped<IProductService, ProductService>();`

Skip this layer when the endpoint only calls an existing library type that already
has a clear interface or needs no fake in tests.

For EF Core patterns, use the `optimizing-ef-core-queries` skill.

## Step 7: `.http` test file

Add a `.http` file in the project root with at least one realistic request per
new endpoint, including an error path (for example a missing ID). Match the port
in `launchSettings.json`.

```http
@baseUrl = http://localhost:5000

### Get product by ID
GET {{baseUrl}}/api/products/1

### Create a product
POST {{baseUrl}}/api/products
Content-Type: application/json

{ "name": "Wireless Mouse", "price": 29.99 }
```

## Step 8: Verify

1. `dotnet build` with zero errors and zero warnings.
2. Start the app and confirm `/openapi/v1.json` lists the new endpoints.
3. Run the `.http` requests and confirm status codes.

## Checklist

- [ ] Status codes match the Step 3 table; POST returns `201` with `Location`; DELETE returns `204`
- [ ] `CancellationToken` in every endpoint and forwarded downstream
- [ ] `TypedResults` with explicit `Results<T1, T2>` return types
- [ ] DTOs are `sealed record`, have `<summary>` comments, use `DateTimeOffset`; no entities exposed
- [ ] Enums serialize as strings; errors are Problem Details
- [ ] Every endpoint has name, summary, description and `Produces` metadata
- [ ] Any service has an interface registered in DI; exception handlers live in `Middleware/`
- [ ] `.http` file covers every new endpoint; build passes clean
