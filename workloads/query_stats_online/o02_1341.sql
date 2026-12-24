SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2013-03-08 06:04:11'::timestamp;
