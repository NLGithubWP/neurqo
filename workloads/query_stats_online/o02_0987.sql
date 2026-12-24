SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2011-02-25 18:14:25'::timestamp AND c.Score=3;
