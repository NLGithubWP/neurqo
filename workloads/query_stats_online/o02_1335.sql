SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2011-01-05 08:47:12'::timestamp AND c.Score=0;
