SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND u.CreationDate>='2014-09-07 22:54:14'::timestamp AND u.UpVotes>=14;
