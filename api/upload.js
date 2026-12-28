export default async function handler(req, res) {
  const webhookUrl = process.env.DISCORD_WEBHOOK_URL;

  if (!webhookUrl) {
    return res.status(500).json({ error: "Webhook not configured" });
  }

  // Forward the request to Discord
  const response = await fetch(webhookUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req.body), // or handle FormData if you're sending a file
  });

  const data = await response.json();
  res.status(response.status).json(data);
}
