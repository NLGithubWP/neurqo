SELECT COUNT(*) FROM badges as b, posts as p WHERE b.UserId = p.OwnerUserId AND b.Date<='2010-08-05 14:21:04'::timestamp AND p.CommentCount>=0 AND p.CommentCount<=0;
