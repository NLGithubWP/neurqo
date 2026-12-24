SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-08-23 19:56:35'::timestamp AND c.Score=3;
