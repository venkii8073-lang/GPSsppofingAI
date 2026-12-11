/**
 * Google Apps Script Web App template for MASS GPS Spoofing Gmail Notifications.
 *
 * Deployment steps:
 * 1. Go to https://script.google.com/ and create a new project.
 * 2. Paste this code into Code.gs.
 * 3. Click Deploy -> New deployment -> Web app:
 *    - Execute as: Me
 *    - Who has access: Anyone (or Anyone within your organization)
 * 4. Copy the Web App URL into `.env` as APPS_SCRIPT_WEBHOOK_URL=...
 *    (Never commit the real URL to source control.)
 */

function doGet(e) {
  try {
    var params = (e && e.parameter) ? e.parameter : {};
    var recipient = params.recipient || Session.getEffectiveUser().getEmail();
    var vesselId = params.vesselId || "Unknown";
    var lat = params.lat || "0";
    var lon = params.lon || "0";
    var prob = params.prob || "0";
    var timestamp = params.timestamp || new Date().toISOString();

    var mapsUrl = "https://www.google.com/maps?q=" + encodeURIComponent(lat + "," + lon);
    var subject = "[MASS GPS Spoofing Alert] Vessel " + vesselId + " (p=" + prob + ")";
    var body = [
      "Confirmed GPS Spoofing Alert",
      "Vessel ID: " + vesselId,
      "Spoofing Probability: " + prob,
      "Global Coordinates: " + lat + ", " + lon,
      "Timestamp: " + timestamp,
      "Google Maps: " + mapsUrl
    ].join("\n");

    MailApp.sendEmail(recipient, subject, body);

    return ContentService
      .createTextOutput(JSON.stringify({ status: "ok", mode: "single_alert", recipient: recipient }))
      .setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService
      .createTextOutput(JSON.stringify({ status: "error", message: String(err) }))
      .setMimeType(ContentService.MimeType.JSON);
  }
}

function doPost(e) {
  try {
    var payload = JSON.parse((e && e.postData && e.postData.contents) ? e.postData.contents : "{}");
    var recipient = payload.recipient || Session.getEffectiveUser().getEmail();
    var subject = payload.subject || "[MASS GPS Alert] Fleet Unconditional Ships Report";
    var textBody = payload.textBody || "No report body supplied.";
    var htmlBody = payload.htmlBody || null;

    if (htmlBody) {
      MailApp.sendEmail({
        to: recipient,
        subject: subject,
        body: textBody,
        htmlBody: htmlBody
      });
    } else {
      MailApp.sendEmail(recipient, subject, textBody);
    }

    return ContentService
      .createTextOutput(JSON.stringify({
        status: "ok",
        mode: payload.action || "head_digest",
        recipient: recipient,
        flaggedShipsCount: payload.flaggedShipsCount || 0
      }))
      .setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService
      .createTextOutput(JSON.stringify({ status: "error", message: String(err) }))
      .setMimeType(ContentService.MimeType.JSON);
  }
}
