SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-11-21 22:53:59'::timestamp AND c.Score=6;
