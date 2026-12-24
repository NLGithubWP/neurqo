SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2012-09-23 22:23:35'::timestamp AND c.Score=7;
