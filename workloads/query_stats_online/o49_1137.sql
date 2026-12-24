SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CommentCount>=10 AND u.CreationDate>='2014-08-16 03:20:52'::timestamp;
