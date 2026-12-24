SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-07-29 05:29:52'::timestamp AND c.CreationDate>='2014-05-18 04:40:04'::timestamp AND c.Score=0;
