export const config = {
  api: { bodyParser: false }, // let us read the raw stream
};

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ error: "POST only" });
  }

  const webhookUrl = process.env.DISCORD_WEBHOOK_URL;
  if (!webhookUrl) {
    return res.status(500).json({ error: "Webhook not configured" });
  }

  try {
    // Read the raw request body (the multipart/form-data bytes)
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = Buffer.concat(chunks);

    // Forward the EXACT same Content-Type header + body to Discord.
    // The boundary in the header matches the boundary in the body,
    // so Discord can parse it correctly.
    const discordRes = await fetch(webhookUrl, {
      method: "POST",
      headers: {
        "Content-Type": req.headers["content-type"],
      },
      body,
    });

    if (!discordRes.ok) {
      const text = await discordRes.text();
      return res.status(discordRes.status).json({ error: text });
    }

    return res.status(200).json({ ok: true });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: "Upload failed" });
  }
}
