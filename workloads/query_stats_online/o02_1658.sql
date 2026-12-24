SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-08-12 05:17:04'::timestamp AND c.Score=5;
