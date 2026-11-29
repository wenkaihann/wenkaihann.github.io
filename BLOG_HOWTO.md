# Writing a blog post

GitHub Pages builds the blog with Jekyll automatically. You only write Markdown.

1. Copy `_drafts/example-post.md` into `_posts/` and rename it
   `YYYY-MM-DD-short-title.md`, e.g. `_posts/2026-12-01-why-base-editing.md`.
   The date in the filename is the post date; the rest becomes the URL
   (`/blog/2026/12/01/why-base-editing/`).
2. Edit the front matter (`title`, `description`, `tags`) and write the body.
   Keep `math: true` only if the post has equations.
3. Put images in `figs/blog/` and reference them as `/figs/blog/name.png`.
4. Commit and push:

   ```
   git add _posts figs/blog
   git commit -m "New post: short title"
   git push
   ```

The post shows up on `/blog/`, on the homepage "Writing" section (latest 3),
and in the RSS feed at `/blog/feed.xml` about a minute after pushing.

Notes
- Work-in-progress posts can live in `_drafts/`; they are never published.
- Math: `$$...$$` inline or on its own lines for display (kramdown syntax;
  single `$` is not math).
- Check build errors under the repo's **Actions** tab on GitHub if a post doesn't appear.
