/* The serve contract accepts a fitting prompt even if the requested output
 * budget is too large, and never turns a read-only request into generation. */
#define main dsv41_main_unused
#include "../deepseek_v41.c"
#undef main
#include <limits.h>

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; \
} } while (0)

static int test_v41_image_wire_and_refusal(void) {
    /* Issue #3471: max_image_tokens=1024 produces up to 9189 ViT patches
     * (9189 * 3 * 14 * 14 * 4 = 21,612,528 B > 16 MiB). */
    const uint64_t max_1024_bytes = 9189ULL * 3 * 14 * 14 * sizeof(float);
    CHECK(v41_wire.max_payload_bytes >= max_1024_bytes);

    /* Over-cap IMAGE reports an error, records failed_id, and suppresses the
     * paired SUBMIT that already sits behind it without suppressing later ones. */
    FILE *out = tmpfile();
    CHECK(out != NULL);
    V41PendingImage img;
    memset(&img, 0, sizeof img);
    img.pixels = (float *)malloc(sizeof(float));
    CHECK(img.pixels != NULL);
    img.h = 1;
    img.w = 1;

    ColiServeCommand over_cmd;
    memset(&over_cmd, 0, sizeof over_cmd);
    over_cmd.kind = COLI_SERVE_COMMAND_IMAGE;
    snprintf(over_cmd.id, sizeof over_cmd.id, "img-1");
    over_cmd.payload_bytes = v41_wire.max_payload_bytes + 4;
    v41_serve_bad_request(out, &over_cmd, &img);
    CHECK(img.pixels == NULL && img.h == 0 && img.w == 0);

    ColiServeCommand paired_submit;
    memset(&paired_submit, 0, sizeof paired_submit);
    paired_submit.kind = COLI_SERVE_COMMAND_SUBMIT;
    snprintf(paired_submit.id, sizeof paired_submit.id, "img-1");
    CHECK(v41_serve_skip_failed_image_submit(&img, &paired_submit) == 1);

    ColiServeCommand next_submit;
    memset(&next_submit, 0, sizeof next_submit);
    next_submit.kind = COLI_SERVE_COMMAND_SUBMIT;
    snprintf(next_submit.id, sizeof next_submit.id, "req-2");
    CHECK(v41_serve_skip_failed_image_submit(&img, &next_submit) == 0);

    /* Invalid-grid IMAGE reports "bad image header" and suppresses its SUBMIT. */
    ColiServeCommand grid_cmd;
    memset(&grid_cmd, 0, sizeof grid_cmd);
    grid_cmd.kind = COLI_SERVE_COMMAND_IMAGE;
    snprintf(grid_cmd.id, sizeof grid_cmd.id, "img-2");
    grid_cmd.payload_bytes = 16;
    v41_serve_bad_request(out, &grid_cmd, &img);
    snprintf(paired_submit.id, sizeof paired_submit.id, "img-2");
    CHECK(v41_serve_skip_failed_image_submit(&img, &paired_submit) == 1);

    /* Mismatched grid/bytes in v41_serve_take_image writes an error and sets failed_id. */
    Model dummy;
    memset(&dummy, 0, sizeof dummy);
    Vision dummy_vision;
    memset(&dummy_vision, 0, sizeof dummy_vision);
    dummy.vision = &dummy_vision;
    dummy.c.vision_patch = 14;
    ColiServeCommand mismatch_cmd;
    memset(&mismatch_cmd, 0, sizeof mismatch_cmd);
    mismatch_cmd.kind = COLI_SERVE_COMMAND_IMAGE;
    snprintf(mismatch_cmd.id, sizeof mismatch_cmd.id, "img-3");
    mismatch_cmd.grid_h = 1;
    mismatch_cmd.grid_w = 1;
    mismatch_cmd.payload_bytes = 16;
    v41_serve_take_image(&dummy, out, &mismatch_cmd, &img);
    snprintf(paired_submit.id, sizeof paired_submit.id, "img-3");
    CHECK(v41_serve_skip_failed_image_submit(&img, &paired_submit) == 1);

    char buf[512];
    CHECK(fflush(out) == 0);
    rewind(out);
    size_t n = fread(buf, 1, sizeof buf - 1, out);
    buf[n] = 0;
    fclose(out);
    static const char expected[] =
        "ERROR img-1 IMAGE payload too large\n"
        "ERROR img-2 bad image header\n"
        "ERROR img-3 IMAGE payload does not match its grid\n";
    CHECK(strcmp(buf, expected) == 0);
    return 0;
}

int main(void) {
    CHECK(serve_budget(20, 5000, 4096, 0) == 4076);
    CHECK(serve_budget(20, 10, 4096, 0) == 10);
    CHECK(serve_budget(4095, 5000, 4096, 0) == 1);
    CHECK(serve_budget(4096, 1, 4096, 0) == -1);
    CHECK(serve_budget(4097, 1, 4096, 0) == -1);
    CHECK(serve_budget(0, 1, 4096, 0) == -1);
    CHECK(serve_budget(20, 0, 4096, 0) == 256);
    CHECK(serve_budget(4095, 0, 4096, 0) == 1);
    CHECK(serve_budget(4096, 0, 4096, 1) == 0);
    CHECK(serve_budget(4097, 0, 4096, 1) == -1);
    CHECK(serve_budget(20, 0, 4096, 1) == 0);
    CHECK(serve_budget(4095, 100, 4096, 1) == 1);
    CHECK(serve_budget(20, INT_MAX, 4096, 0) == 4076);
    if (test_v41_image_wire_and_refusal() != 0) return 1;
    puts("dsv41 serve budget: ok");
    return 0;
}
