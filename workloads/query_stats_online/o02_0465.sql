SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2011-08-12 03:28:40'::timestamp AND c.Score=5;
