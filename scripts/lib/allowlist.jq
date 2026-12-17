# Shared by the filters in this directory. Expects $allowed: an array of GitHub logins.
# A missing or empty author is never allowed.
def allowed_author:
  ((.author.login? // "") | ascii_downcase) as $login
  | $login != "" and any($allowed[]; ascii_downcase == $login);
