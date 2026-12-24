SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=3 AND u.CreationDate<='2013-04-15 18:17:25'::timestamp;
